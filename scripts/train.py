#!/usr/bin/env python
"""Train OSCAR on SIRST-V2 (baseline, HPO fine-tune, or final run).

Ported from the notebook's validate-or-train cells (baseline: cell 69,
final: cell 82) plus the config-generator/hard-gate scripts (cells 64/65),
now driven by a single YAML config instead of hardcoded notebook cells, and
extended with resumable early stopping (spec section 6.A — the original
notebook always ran a fixed epoch count).

Per spec section 7: this script never uses ``--no-validate`` and never
fabricates a validation loss; the only validation signal is mNoCoAP,
produced by mmdet's own evaluation hook every epoch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml  # noqa: E402

from oscar_pipeline import checkpointing, config_builder  # noqa: E402
from oscar_pipeline.experiment_tracking import RunTracker  # noqa: E402
from oscar_pipeline.logging_utils import setup_logger  # noqa: E402
from oscar_pipeline.mlflow_utils import MLflowSession  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("train")


def load_pipeline_config(path: Path | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_dataset_audit(paths: ProjectPaths, skip_check: bool) -> None:
    audit_path = paths.report_dir / "audit" / "dataset_audit.json"
    if skip_check:
        logger.warning("--skip-audit-check passed; NOT verifying dataset_audit.json.")
        return
    if not audit_path.exists():
        logger.error(
            "No dataset audit found at %s. Run scripts/audit_dataset.py first "
            "(spec: training must not start before a passing audit).",
            audit_path,
        )
        raise SystemExit(1)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("passed", False):
        logger.error("Dataset audit did not pass: %s", audit_path)
        raise SystemExit(1)
    logger.info("Dataset audit OK (%s).", audit_path)


def resolve_resume_checkpoint(
    resume_arg: str, work_dir: Path
) -> str | None:
    if resume_arg == "none":
        return None
    if resume_arg == "auto":
        checkpoint = work_dir / "latest.pth"
        if checkpoint.exists():
            logger.info("Auto-resuming from %s", checkpoint)
            return str(checkpoint)
        logger.info("No latest.pth in %s; starting fresh.", work_dir)
        return None
    checkpoint = Path(resume_arg)
    if not checkpoint.exists():
        raise FileNotFoundError(f"--resume path does not exist: {checkpoint}")
    return str(checkpoint)


def build_dependency_versions() -> dict[str, str]:
    versions = {}
    for module_name in ("torch", "mmcv", "mmdet", "mmseg", "optuna", "mlflow"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[module_name] = "not_installed"
    return versions


def promote_checkpoints(
    paths: ProjectPaths,
    work_dir: Path,
    run_name: str,
    pipeline_cfg: dict[str, Any],
    audit_split_hash: str | None,
) -> dict[str, Path]:
    dest_dir = paths.checkpoint_dir / run_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    promoted: dict[str, Path] = {}

    base_metadata = checkpointing.CheckpointMetadata(
        hyperparameters=pipeline_cfg.get("training", {}),
        git_commit=checkpointing.get_git_commit(paths.repo_dir),
        docker_image_tag=os.environ.get("DOCKER_IMAGE_TAG"),
        dependency_versions=build_dependency_versions(),
        dataset_split_hash=audit_split_hash,
        random_seed=pipeline_cfg.get("training", {}).get("seed"),
    )

    last_source = checkpointing.select_checkpoint(work_dir, prefer_best=False)
    if last_source:
        base_metadata.selection_strategy = "last_epoch"
        promoted["last"] = dest_dir / "last.pth"
        checkpointing.promote(
            last_source, promoted["last"], base_metadata, dest_dir / "last.json"
        )

    best_source = checkpointing.select_checkpoint(work_dir, prefer_best=True)
    if best_source and best_source != last_source:
        base_metadata.selection_strategy = "best_metric"
        promoted["best_mnocoap"] = dest_dir / "best_mnocoap.pth"
        checkpointing.promote(
            best_source, promoted["best_mnocoap"], base_metadata, dest_dir / "best_mnocoap.json"
        )
    elif best_source:
        promoted["best_mnocoap"] = promoted.get("last")

    early_stop_metadata_path = work_dir / "early_stopping_metadata.json"
    if early_stop_metadata_path.exists():
        es_meta = json.loads(early_stop_metadata_path.read_text(encoding="utf-8"))
        if es_meta.get("stop_reason"):
            base_metadata.selection_strategy = f"early_stopping:{es_meta['stop_reason']}"
            source = best_source or last_source
            if source:
                promoted["early_stop"] = dest_dir / "early_stop.pth"
                checkpointing.promote(
                    source, promoted["early_stop"], base_metadata, dest_dir / "early_stop.json"
                )
        (dest_dir / "early_stopping_state.json").write_text(
            json.dumps(es_meta, indent=2), encoding="utf-8"
        )

    return promoted


def apply_best_trial_params(paths: ProjectPaths, training_cfg: dict[str, Any]) -> dict[str, Any]:
    """Auto-transfer the winning HPO trial's hyperparameters (spec section 10).

    ``training_cfg["from_best_trial"]: true`` in the YAML config means "fill
    lr/weight_decay/warmup_iters/load_from from
    ``outputs/experiments/hpo_trials/best_trial.json``" instead of hardcoding
    them — this is the automatic HPO -> final-config handoff the spec asks
    for, and it is exact (unlike the notebook's cell 78/81 regex-recovery
    workaround) because ``scripts/run_hpo.py`` always writes ``best_params``.
    """
    best_trial_path = paths.experiment_dir / "hpo_trials" / "best_trial.json"
    if not best_trial_path.exists():
        raise FileNotFoundError(
            f"training.from_best_trial=true but {best_trial_path} does not exist. "
            "Run scripts/run_hpo.py first."
        )
    best = json.loads(best_trial_path.read_text(encoding="utf-8"))
    params = best.get("best_params") or {}
    missing = [k for k in ("lr", "weight_decay", "warmup_iters") if k not in params]
    if missing:
        raise RuntimeError(f"best_trial.json is missing required params: {missing}")

    merged = dict(training_cfg)
    merged.update(params)
    merged["load_from"] = best["best_checkpoint"]
    logger.info(
        "Auto-transferred best HPO trial #%d params into final config: %s",
        best["best_trial"], params,
    )
    return merged


def merge_epoch_metrics(
    train_rows: list[dict[str, float]], validation_rows: list[dict[str, float]]
) -> dict[int, dict[str, Any]]:
    """One row per epoch: mean of each train metric over that epoch's
    iterations (except ``lr``, which uses the last value), plus that
    epoch's validation metrics if present. Feeds ``RunTracker.log_epoch_metrics``.
    """
    by_epoch: dict[int, dict[str, Any]] = {}
    train_by_epoch: dict[int, list[dict[str, float]]] = {}
    for row in train_rows:
        train_by_epoch.setdefault(row["epoch"], []).append(row)

    for epoch, rows in train_by_epoch.items():
        merged: dict[str, Any] = {}
        keys = {k for r in rows for k in r if k not in ("epoch", "iteration", "iterations_per_epoch", "global_step")}
        for key in keys:
            values = [r[key] for r in rows if key in r]
            if not values:
                continue
            merged[f"train_{key}"] = values[-1] if key == "lr" else sum(values) / len(values)
        by_epoch[epoch] = merged

    for row in validation_rows:
        epoch = row["epoch"]
        merged = by_epoch.setdefault(epoch, {})
        for key, value in row.items():
            if key not in ("epoch", "validation_iteration"):
                merged[f"validation_{key}"] = value

    return dict(sorted(by_epoch.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Pipeline YAML config (configs/**/*.yaml)")
    parser.add_argument("--resume", default="auto", help="'auto', 'none', or a checkpoint path")
    parser.add_argument("--skip-audit-check", action="store_true")
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    paths.ensure_output_dirs()
    pipeline_cfg = load_pipeline_config(args.config)
    run_name = pipeline_cfg["run_name"]
    mode = pipeline_cfg.get("mode", "hpo")

    tracker = RunTracker(paths, experiment_name=run_name, config=pipeline_cfg, command=sys.argv)
    with tracker.track():
        return _run_training(paths, pipeline_cfg, run_name, mode, args, tracker)


def _run_training(
    paths: ProjectPaths,
    pipeline_cfg: dict[str, Any],
    run_name: str,
    mode: str,
    args: argparse.Namespace,
    tracker: RunTracker,
) -> int:
    check_dataset_audit(paths, args.skip_audit_check)

    audit_path = paths.report_dir / "audit" / "split_hashes.json"
    split_hash = None
    if audit_path.exists():
        split_hashes = json.loads(audit_path.read_text(encoding="utf-8"))
        split_hash = split_hashes.get("train", {}).get("combined_hash")

    dataset_cfg = pipeline_cfg["dataset"]
    training_cfg = pipeline_cfg["training"]
    if training_cfg.get("from_best_trial"):
        training_cfg = apply_best_trial_params(paths, training_cfg)
    work_dir = paths.experiment_dir / run_name
    work_dir.mkdir(parents=True, exist_ok=True)

    early_stopping_cfg = pipeline_cfg.get("early_stopping")
    hook_kwargs = None
    if early_stopping_cfg:
        hook_kwargs = dict(early_stopping_cfg)
        hook_kwargs["metadata_path"] = str(work_dir / "early_stopping_metadata.json")

    generated_config_path = paths.configs_dir / "generated" / f"{run_name}.py"
    cfg = config_builder.build_config(
        base_config_path=pipeline_cfg["base_config"],
        output_path=generated_config_path,
        splits=config_builder.DatasetSplitPaths(
            root=Path(dataset_cfg["root"]),
            train_ann_file=Path(dataset_cfg["train_split"]),
            val_ann_file=Path(dataset_cfg["val_split"]),
            test_ann_file=Path(dataset_cfg["test_split"]),
        ),
        overrides=config_builder.TrainingOverrides(
            lr=training_cfg["lr"],
            weight_decay=training_cfg["weight_decay"],
            warmup_iters=training_cfg["warmup_iters"],
            epochs=early_stopping_cfg["max_epochs"] if early_stopping_cfg else training_cfg["epochs"],
            batch_size=training_cfg["batch_size"],
            workers=training_cfg.get("workers", 2),
            load_from=training_cfg.get("load_from"),
            save_best=True,
            early_stopping=hook_kwargs,
        ),
        work_dir=work_dir,
    )
    config_builder.verify_official_recipe(cfg, mode=mode)
    logger.info("Generated + gated config: %s", generated_config_path)

    resume_from = resolve_resume_checkpoint(args.resume, work_dir)

    train_det = paths.repo_dir / "tools" / "train_det.py"
    command = [sys.executable, str(train_det), str(generated_config_path)]

    gpu_available = False
    try:
        import torch  # type: ignore

        gpu_available = torch.cuda.is_available()
    except ImportError:
        pass

    if gpu_available:
        command += ["--gpu-id", args.gpu_id, "--seed", str(training_cfg.get("seed", 42)), "--deterministic"]
    else:
        logger.warning("No GPU detected — attempting CPU training (unverified, likely very slow).")
        command += ["--seed", str(training_cfg.get("seed", 42)), "--deterministic"]
    if resume_from:
        command += ["--resume-from", resume_from]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"

    log_path = paths.log_dir / f"{run_name}_train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Launching training: %s", " ".join(command))

    with open(log_path, "a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command, cwd=str(paths.repo_dir), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1,
        )
        for line in process.stdout:  # type: ignore[union-attr]
            print(line, end="", flush=True)
            log_file.write(line)
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(
            f"Training subprocess exited with code {return_code} (see {log_path})"
        )

    from oscar_pipeline.logging_utils import parse_training_log, parse_validation_log
    from oscar_pipeline.metrics import TRAIN_METRIC_MAP, VALIDATION_METRIC_MAP

    train_rows = parse_training_log(log_path)
    validation_rows = parse_validation_log(log_path)

    for epoch, merged in merge_epoch_metrics(train_rows, validation_rows).items():
        tracker.log_epoch_metrics(epoch, merged)
    if validation_rows:
        best_row = max(
            (r for r in validation_rows if "mNoCoAP" in r), key=lambda r: r["mNoCoAP"], default=None
        )
        if best_row is not None:
            tracker.summary.best_metric = {"epoch": best_row["epoch"], "validation_mNoCoAP": best_row["mNoCoAP"]}

    promoted = promote_checkpoints(paths, work_dir, run_name, pipeline_cfg, split_hash)
    logger.info("Promoted checkpoints: %s", {k: str(v) for k, v in promoted.items()})
    (tracker.run_dir / "checkpoints" / "canonical_checkpoint_paths.json").write_text(
        json.dumps({k: str(v) for k, v in promoted.items()}, indent=2), encoding="utf-8"
    )
    # Checkpoints are referenced, not copied, into the run folder: .pth files
    # are large and already live at a stable, canonical path
    # (outputs/checkpoints/<run_name>/) that every other script reads from.

    if not args.no_mlflow:
        session = MLflowSession(paths)
        with session.start_run(
            run_name=run_name,
            tags={
                "run_type": "train",
                "mode": mode,
                "resumed": str(bool(resume_from)),
                "run_id": tracker.run_id,
                "git_commit": checkpointing.get_git_commit(paths.repo_dir) or "unknown",
                "docker_image": os.environ.get("DOCKER_IMAGE_TAG", "unknown"),
            },
        ):
            session.log_params(training_cfg)
            session.log_artifact_with_retry(generated_config_path, artifact_path="configs")
            session.log_artifact_with_retry(log_path, artifact_path="logs")

            for source_key, metric_name in TRAIN_METRIC_MAP.items():
                points = [(r["global_step"], r[source_key]) for r in train_rows if source_key in r]
                if points:
                    run_id = session._mlflow.active_run().info.run_id  # type: ignore[union-attr]
                    session.log_metrics_batch(run_id, metric_name, points)

            for source_key, metric_name in VALIDATION_METRIC_MAP.items():
                points = [(r["epoch"], r[source_key]) for r in validation_rows if source_key in r]
                if points:
                    run_id = session._mlflow.active_run().info.run_id  # type: ignore[union-attr]
                    session.log_metrics_batch(run_id, metric_name, points)

    logger.info("Training complete for run '%s' (run_id=%s).", run_name, tracker.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
