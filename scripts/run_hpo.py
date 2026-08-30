#!/usr/bin/env python
"""Optuna hyperparameter search for OSCAR fine-tuning (spec section 10).

Ported from the notebook's authoritative HPO runner
(``oscar_hpo_resume_safe.py``, cell 71 — NOT the earlier ``--cfg-options``
skeleton in cell 35): seeded TPE sampler, per-trial config dump, train then
separately evaluate via ``tools/test_det.py --eval mNoCoAP``, resume-by-
counting-COMPLETE-trials, ``catch=`` fault tolerance.

Extended per spec section 10 with things the notebook did not have:
* optional PostgreSQL storage (in addition to SQLite)
* stale RUNNING-trial recovery (marks orphaned RUNNING trials FAIL on start)
* explicit failure-reason capture per trial
* NaN mNoCoAP -> automatic FAIL
* MedianPruner / HyperbandPruner, pruning on ``validation/mNoCoAP`` via an
  epoch-by-epoch resume loop (only used when a pruner is configured; with
  ``pruner: none`` — the default, matching the original notebook — trials
  run as a single full-length subprocess exactly as before)

The HPO validation split (``dataset.val``) must never be ``test_full`` — see
``scripts/prepare_splits.py``; the protected test split is evaluated exactly
once, only in ``scripts/test.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlflow

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml  # noqa: E402

from oscar_pipeline import config_builder  # noqa: E402
from oscar_pipeline.logging_utils import parse_final_evaluation, setup_logger  # noqa: E402
from oscar_pipeline.mlflow_utils import MLflowSession  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("run_hpo")


def run_live(command, cwd, env, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command, cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1,
        )
        for line in process.stdout:  # type: ignore[union-attr]
            print(line, end="", flush=True)
            log_file.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}: {' '.join(command)}")


def select_best_trial_checkpoint(trial_dir: Path) -> Path:
    from oscar_pipeline.checkpointing import select_checkpoint

    checkpoint = select_checkpoint(trial_dir, prefer_best=True)
    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint produced in {trial_dir}")
    return checkpoint


def build_pruner(pruner_cfg: dict[str, Any] | None):
    import optuna

    if not pruner_cfg or pruner_cfg.get("type", "none") == "none":
        return None
    pruner_type = pruner_cfg["type"]
    if pruner_type == "median":
        return optuna.pruners.MedianPruner(
            n_startup_trials=pruner_cfg.get("n_startup_trials", 5),
            n_warmup_steps=pruner_cfg.get("n_warmup_steps", 2),
        )
    if pruner_type == "hyperband":
        return optuna.pruners.HyperbandPruner(
            min_resource=pruner_cfg.get("min_resource", 1),
            max_resource=pruner_cfg.get("max_resource", "auto"),
        )
    raise ValueError(f"Unknown pruner type: {pruner_type!r}")


def make_objective(
    args, paths: ProjectPaths, hpo_cfg: dict[str, Any], pruner_enabled: bool, mlflow_session: MLflowSession
):
    import gc

    def objective(trial):
        import optuna

        params = {
            "lr": trial.suggest_float("lr", 5e-5, 5e-4, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True),
            "warmup_iters": trial.suggest_categorical("warmup_iters", [250, 500, 1000]),
        }
        trial_dir = paths.experiment_dir / "hpo_trials" / f"trial_{trial.number:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        (trial_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

        dataset_cfg = hpo_cfg["dataset"]
        target_epochs = hpo_cfg["training"]["epochs"]

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"

        tags = {
            "run_type": "hpo_trial",
            "optuna_study": hpo_cfg["study_name"],
            "hpo_trial_number": str(trial.number),
        }

        try:
            if mlflow.active_run() is not None:
                mlflow.end_run()

            with mlflow_session.start_run(run_name=f"trial_{trial.number:03d}", tags=tags):
                mlflow_session.log_params(params)

                epochs_this_run = 1 if pruner_enabled else target_epochs
                resume_from = hpo_cfg["training"].get("load_from")
                score = float("nan")

                while True:
                    config_path = trial_dir / "trial_config.py"
                    cfg = config_builder.build_config(
                        base_config_path=hpo_cfg["base_config"],
                        output_path=config_path,
                        splits=config_builder.DatasetSplitPaths(
                            root=Path(dataset_cfg["root"]),
                            train_ann_file=Path(dataset_cfg["train_split"]),
                            val_ann_file=Path(dataset_cfg["val_split"]),
                            test_ann_file=Path(dataset_cfg["val_split"]),
                        ),
                        overrides=config_builder.TrainingOverrides(
                            lr=params["lr"], weight_decay=params["weight_decay"],
                            warmup_iters=params["warmup_iters"], epochs=epochs_this_run,
                            batch_size=hpo_cfg["training"]["batch_size"],
                            workers=hpo_cfg["training"].get("workers", 2),
                            load_from=resume_from, save_best=True, max_keep_ckpts=2,
                        ),
                        work_dir=trial_dir,
                    )
                    config_builder.verify_official_recipe(cfg, mode="hpo")

                    run_live(
                        [sys.executable, str(paths.repo_dir / "tools" / "train_det.py"), str(config_path),
                         "--seed", str(hpo_cfg["training"].get("seed", 42)), "--deterministic"],
                        paths.repo_dir, env, trial_dir / "train.log",
                    )

                    checkpoint = select_best_trial_checkpoint(trial_dir)
                    eval_dir = trial_dir / "evaluation"
                    eval_log = eval_dir / "eval.log"
                    run_live(
                        [sys.executable, str(paths.repo_dir / "tools" / "test_det.py"), str(config_path),
                         str(checkpoint), "--eval", "mNoCoAP", "--work-dir", str(eval_dir),
                         "--out", str(eval_dir / "predictions.pkl")],
                        paths.repo_dir, env, eval_log,
                    )
                    parsed = parse_final_evaluation(eval_log.read_text(encoding="utf-8", errors="replace"))
                    if "mNoCoAP" not in parsed:
                        raise RuntimeError("mNoCoAP not found in evaluation log")
                    score = parsed["mNoCoAP"]

                    if math.isnan(score):
                        raise RuntimeError("NaN mNoCoAP — auto-failing trial")

                    mlflow_session.log_metric_with_retry(
                        "validation/mNoCoAP", score, step=epochs_this_run
                    )

                    if not pruner_enabled or epochs_this_run >= target_epochs:
                        break

                    trial.report(score, step=epochs_this_run)
                    if trial.should_prune():
                        trial.set_user_attr("pruned_at_epoch", epochs_this_run)
                        raise optuna.TrialPruned()

                    resume_from = str(checkpoint)
                    epochs_this_run += 1

                result = {"trial": trial.number, "value": score, "params": params, "checkpoint": str(checkpoint)}
                (trial_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                trial.set_user_attr("checkpoint", str(checkpoint))
                mlflow_session.log_artifact_with_retry(trial_dir / "result.json", artifact_path="hpo_trials")
                return score
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            (trial_dir / "error.txt").write_text(repr(exc), encoding="utf-8")
            trial.set_user_attr("failure_reason", repr(exc))
            raise
        finally:
            gc.collect()
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    return objective


def recover_stale_running_trials(study) -> int:
    import optuna

    stale = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,))
    for trial in stale:
        logger.warning(
            "Marking stale RUNNING trial %d as FAIL (orphaned from a previous crashed run).",
            trial.number,
        )
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    return len(stale)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="HPO pipeline YAML config")
    args = parser.parse_args()

    import optuna

    paths = ProjectPaths.from_env()
    paths.ensure_output_dirs()
    with open(args.config, encoding="utf-8") as f:
        hpo_cfg = yaml.safe_load(f)

    pruner_cfg = hpo_cfg.get("pruner")
    pruner = build_pruner(pruner_cfg)
    pruner_enabled = pruner is not None

    study = optuna.create_study(
        study_name=hpo_cfg["study_name"],
        storage=hpo_cfg["storage"],
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=hpo_cfg["training"].get("seed", 42)),
        pruner=pruner,
        load_if_exists=True,
    )

    recovered = recover_stale_running_trials(study)
    if recovered:
        logger.info("Recovered %d stale RUNNING trial(s).", recovered)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    remaining = max(0, hpo_cfg["target_trials"] - len(complete))
    logger.info(
        "Completed trials: %d, target: %d, remaining: %d",
        len(complete), hpo_cfg["target_trials"], remaining,
    )

    mlflow_session = MLflowSession(paths)
    with mlflow_session.start_run(
        run_name=hpo_cfg["study_name"],
        tags={"run_type": "hpo_parent", "pruner": (pruner_cfg or {}).get("type", "none")},
    ):
        mlflow_session.log_params({"study_name": hpo_cfg["study_name"], "target_trials": hpo_cfg["target_trials"]})
        if remaining:
            study.optimize(
                make_objective(args, paths, hpo_cfg, pruner_enabled, mlflow_session),
                n_trials=remaining,
                gc_after_trial=True,
                catch=(RuntimeError, FileNotFoundError),
            )

        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        failed = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        if not complete:
            raise RuntimeError("No completed HPO trial.")

        best = study.best_trial
        summary = {
            "study": hpo_cfg["study_name"],
            "completed_trials": len(complete),
            "failed_trials": len(failed),
            "pruned_trials": len(pruned),
            "best_trial": best.number,
            "best_value": best.value,
            "best_params": best.params,
            "best_checkpoint": best.user_attrs.get("checkpoint"),
            "failure_reasons": {t.number: t.user_attrs.get("failure_reason") for t in failed},
        }
        best_trial_path = paths.experiment_dir / "hpo_trials" / "best_trial.json"
        best_trial_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        mlflow_session.log_metric_with_retry("selection/best_mNoCoAP", best.value)
        mlflow_session.log_metric_with_retry("selection/best_metric_epoch", best.number)
        mlflow_session.log_artifact_with_retry(best_trial_path, artifact_path="hpo")

    logger.info("HPO complete: %s", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
