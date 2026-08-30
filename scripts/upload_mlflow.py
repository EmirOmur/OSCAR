#!/usr/bin/env python
"""Upload selected persistent OSCAR artifacts/metrics to MLflow (DagsHub or local).

Consolidated port of the notebook's three separate upload cells
(``oscar-complete-experiment-artifacts`` full-artifact upload, the
``MlflowClient.log_batch`` train/validation curve backfill, and the
retrying final-test-metric upload) into a single idempotent command, using
:class:`oscar_pipeline.mlflow_utils.MLflowSession` (remote-with-local-
fallback, spec section 9).

Large recursive checkpoint uploads are intentionally avoided. Only canonical
artifacts, logs, configs, metadata, metrics, posthoc results, and
visualizations are uploaded.

Safe to re-run: every run gets a fresh MLflow run tagged with the current git
commit / Docker image tag so re-uploads never silently overwrite history.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.checkpointing import get_git_commit  # noqa: E402
from oscar_pipeline.logging_utils import (  # noqa: E402
    parse_training_log,
    parse_validation_log,
    setup_logger,
)
from oscar_pipeline.metrics import (  # noqa: E402
    TEST_METRIC_MAP,
    TRAIN_METRIC_MAP,
    VALIDATION_METRIC_MAP,
)
from oscar_pipeline.mlflow_utils import MLflowSession  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("upload_mlflow")


def log_selected_artifacts(
    session: MLflowSession,
    folder: Path,
    artifact_path: str,
    allowed_names: set[str],
) -> None:
    """Upload only explicitly selected files from a directory.

    This function intentionally does not recurse into subdirectories.
    It is used for canonical checkpoint and metadata artifacts so large
    epoch_*.pth files cannot be uploaded accidentally.
    """
    if not folder.exists():
        return

    for name in sorted(allowed_names):
        path = folder / name

        if not path.is_file():
            continue

        logger.info(
            "Uploading artifact: %s -> %s",
            path,
            artifact_path,
        )
        session.log_artifact_with_retry(
            path,
            artifact_path=artifact_path,
        )


def upload_run_curves(
    session: MLflowSession,
    run_id: str,
    work_dir: Path,
) -> None:
    """Backfill train/validation metric curves from persistent logs."""
    log_files = sorted(work_dir.glob("*.log"))

    if not log_files:
        logger.info(
            "No logs under %s; skipping curve upload.",
            work_dir,
        )
        return

    train_rows, validation_rows = [], []

    for log_path in log_files:
        train_rows.extend(parse_training_log(log_path))
        validation_rows.extend(parse_validation_log(log_path))

    for source_key, metric_name in TRAIN_METRIC_MAP.items():
        points = [
            (r["global_step"], r[source_key])
            for r in train_rows
            if source_key in r
        ]

        if points:
            count = session.log_metrics_batch(
                run_id,
                metric_name,
                points,
            )
            logger.info(
                "Uploaded %d points for %s",
                count,
                metric_name,
            )

    for source_key, metric_name in VALIDATION_METRIC_MAP.items():
        points = [
            (r["epoch"], r[source_key])
            for r in validation_rows
            if source_key in r
        ]

        if points:
            count = session.log_metrics_batch(
                run_id,
                metric_name,
                points,
            )
            logger.info(
                "Uploaded %d points for %s",
                count,
                metric_name,
            )


def get_experiment_artifact_names(work_dir: Path) -> set[str]:
    """Return small experiment/config/metadata files worth uploading.

    This deliberately considers only direct files under work_dir and never
    recursively traverses subdirectories.

    Included:
      - training logs (*.log)
      - JSON/log JSON (*.json, *.log.json)
      - YAML/YML configs
      - generated Python configs
    """
    allowed_names: set[str] = set()

    for path in work_dir.iterdir():
        if not path.is_file():
            continue

        name = path.name
        suffix = path.suffix.lower()

        if (
            suffix in {".log", ".json", ".yaml", ".yml", ".py"}
            or name.endswith(".log.json")
        ):
            allowed_names.add(name)

    return allowed_names


def get_baseline_checkpoint_artifacts(
    checkpoint_dir: Path,
) -> set[str]:
    """Return canonical baseline checkpoint and metadata artifacts.

    Large epoch_*.pth files are intentionally excluded.
    """
    allowed_names: set[str] = set()

    # Canonical baseline checkpoint.
    best_checkpoint = checkpoint_dir / "best_mnocoap.pth"
    if best_checkpoint.is_file():
        allowed_names.add(best_checkpoint.name)

    # Relevant JSON metadata only.
    for path in checkpoint_dir.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() != ".json":
            continue

        name_lower = path.name.lower()

        if (
            "best" in name_lower
            or "mnocoap" in name_lower
            or "selection" in name_lower
            or "metadata" in name_lower
        ):
            allowed_names.add(path.name)

    return allowed_names


def get_final_checkpoint_artifacts(
    checkpoint_dir: Path,
) -> set[str]:
    """Return canonical final checkpoint and selection metadata artifacts.

    Epoch checkpoints are intentionally excluded.
    """
    allowed_names: set[str] = set()

    # Canonical final checkpoint/artifact.
    for name in (
        "final_selected.pth",
        "final_selected.json",
    ):
        path = checkpoint_dir / name
        if path.is_file():
            allowed_names.add(name)

    # Optional final-selection metadata.
    for path in checkpoint_dir.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() != ".json":
            continue

        name_lower = path.name.lower()

        if (
            "best_mnocoap" in name_lower
            or "early_stop" in name_lower
            or "elbow_selected" in name_lower
        ):
            allowed_names.add(path.name)

    return allowed_names


def get_other_checkpoint_metadata(
    checkpoint_dir: Path,
) -> set[str]:
    """Return only small JSON metadata for non-baseline/non-final runs.

    No checkpoint files are uploaded here.
    """
    return {
        path.name
        for path in checkpoint_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".json"
    }


def upload_run(
    session: MLflowSession,
    paths: ProjectPaths,
    run_name: str,
) -> None:
    work_dir = paths.experiment_dir / run_name
    checkpoint_dir = paths.checkpoint_dir / run_name

    if not work_dir.exists() and not checkpoint_dir.exists():
        logger.warning(
            "Nothing found for run '%s'; skipping.",
            run_name,
        )
        return

    with session.start_run(
        run_name=f"{run_name}_artifact_upload",
        tags={
            "project": "OSCAR SIRST-V2",
            "run_type": "artifact_upload",
            "source_run_name": run_name,
            "git_commit": get_git_commit(paths.repo_dir) or "unknown",
        },
    ) as run:
        run_id = run.info.run_id if hasattr(run, "info") else None

        # ------------------------------------------------------------------
        # Experiment logs/configs/metadata
        # ------------------------------------------------------------------
        if work_dir.exists():
            if run_id:
                upload_run_curves(
                    session,
                    run_id,
                    work_dir,
                )

            selected_work_files = get_experiment_artifact_names(
                work_dir,
            )

            log_selected_artifacts(
                session,
                work_dir,
                artifact_path=f"experiments/{run_name}",
                allowed_names=selected_work_files,
            )

        # ------------------------------------------------------------------
        # Checkpoints
        #
        # IMPORTANT:
        # Do NOT use session.log_folder(checkpoint_dir, ...).
        # That would recursively upload epoch_*.pth files.
        # ------------------------------------------------------------------
        if checkpoint_dir.exists():
            if run_name == "baseline":
                allowed_checkpoint_names = (
                    get_baseline_checkpoint_artifacts(
                        checkpoint_dir,
                    )
                )

                log_selected_artifacts(
                    session,
                    checkpoint_dir,
                    artifact_path=f"checkpoints/{run_name}",
                    allowed_names=allowed_checkpoint_names,
                )

            elif run_name == "final":
                allowed_checkpoint_names = (
                    get_final_checkpoint_artifacts(
                        checkpoint_dir,
                    )
                )

                log_selected_artifacts(
                    session,
                    checkpoint_dir,
                    artifact_path=f"checkpoints/{run_name}",
                    allowed_names=allowed_checkpoint_names,
                )

            else:
                # Other runs: never recursively upload checkpoint files.
                # Keep only lightweight JSON metadata.
                allowed_checkpoint_names = (
                    get_other_checkpoint_metadata(
                        checkpoint_dir,
                    )
                )

                log_selected_artifacts(
                    session,
                    checkpoint_dir,
                    artifact_path=f"checkpoints/{run_name}",
                    allowed_names=allowed_checkpoint_names,
                )

            # Preserve existing final_selected.json metric behavior.
            selection_path = checkpoint_dir / "final_selected.json"

            if selection_path.exists():
                meta = json.loads(
                    selection_path.read_text(
                        encoding="utf-8",
                    )
                )

                session.log_metric_with_retry(
                    "selection/best_mNoCoAP",
                    meta.get("checkpoint", {}).get(
                        "validation_mnocoap"
                    )
                    or 0.0,
                )

        # ------------------------------------------------------------------
        # Final test metrics
        # ------------------------------------------------------------------
        test_metrics_path = (
            paths.experiment_dir
            / "final_test_once"
            / "test_metrics.json"
        )

        if test_metrics_path.exists():
            test_metrics = json.loads(
                test_metrics_path.read_text(
                    encoding="utf-8",
                )
            )

            for metric_name in TEST_METRIC_MAP.values():
                if metric_name in test_metrics:
                    session.log_metric_with_retry(
                        metric_name,
                        test_metrics[metric_name],
                    )

            logger.info(
                "Uploading artifact: %s -> test",
                test_metrics_path,
            )

            session.log_artifact_with_retry(
                test_metrics_path,
                artifact_path="test",
            )

        # ------------------------------------------------------------------
        # Posthoc artifacts
        # ------------------------------------------------------------------
        posthoc_dir = (
            paths.report_dir
            / run_name
            / "posthoc"
        )

        if posthoc_dir.exists():
            logger.info(
                "Uploading posthoc directory: %s",
                posthoc_dir,
            )

            session.log_folder(
                posthoc_dir,
                artifact_path=f"posthoc/{run_name}",
            )

        # ------------------------------------------------------------------
        # Visualization artifacts
        # ------------------------------------------------------------------
        posthoc_viz_dir = (
            paths.visualization_dir
            / run_name
        )

        if posthoc_viz_dir.exists():
            logger.info(
                "Uploading visualization directory: %s",
                posthoc_viz_dir,
            )

            session.log_folder(
                posthoc_viz_dir,
                artifact_path=f"visualizations/{run_name}",
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--run-name",
        action="append",
        default=None,
        help=(
            "Run name(s) to upload (repeatable). "
            "Default: baseline, HPO trial directories excluded, and final."
        ),
    )

    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    session = MLflowSession(paths)

    logger.info(
        "MLflow target: %s (remote=%s)",
        session.tracking_uri,
        session.using_remote,
    )

    # ----------------------------------------------------------------------
    # Global metadata + HPO summary
    # ----------------------------------------------------------------------
    manifest_path = (
        paths.project_root / "environment_manifest.json"
    )

    audit_dir = paths.report_dir / "audit"
    hpo_dir = paths.experiment_dir / "hpo_trials"

    with session.start_run(
        run_name="metadata_and_hpo_summary",
        tags={
            "project": "OSCAR SIRST-V2",
            "run_type": "artifact_upload",
            "scope": "global",
        },
    ):
        if manifest_path.exists():
            logger.info(
                "Uploading artifact: %s -> metadata",
                manifest_path,
            )

            session.log_artifact_with_retry(
                manifest_path,
                artifact_path="metadata",
            )
        else:
            logger.warning(
                "Environment manifest not found: %s",
                manifest_path,
            )

        if audit_dir.exists():
            logger.info(
                "Uploading audit directory: %s",
                audit_dir,
            )

            session.log_folder(
                audit_dir,
                artifact_path="audit",
            )

        # --------------------------------------------------------------
        # HPO best trial summary
        #
        # Keep best_trial.json + best_value + best_params.
        # Do NOT upload trial_* directories.
        # --------------------------------------------------------------
        best_trial_path = hpo_dir / "best_trial.json"

        if best_trial_path.exists():
            best = json.loads(
                best_trial_path.read_text(
                    encoding="utf-8",
                )
            )

            logger.info(
                "Uploading artifact: %s -> hpo",
                best_trial_path,
            )

            session.log_artifact_with_retry(
                best_trial_path,
                artifact_path="hpo",
            )

            session.log_metric_with_retry(
                "selection/best_mNoCoAP",
                best.get("best_value", 0.0),
            )

            for key, value in (
                best.get("best_params") or {}
            ).items():
                session.log_params(
                    {
                        f"best_{key}": value,
                    }
                )

        # IMPORTANT:
        # Intentionally do NOT upload:
        #
        # for trial_dir in sorted(hpo_dir.glob("trial_*")):
        #     session.log_folder(
        #         trial_dir,
        #         artifact_path=f"hpo_trials/{trial_dir.name}",
        #     )
        #
        # HPO trial directories contain large epoch checkpoint files.
        # best_trial.json above is the canonical HPO summary artifact.

    # ----------------------------------------------------------------------
    # Individual experiment runs
    # ----------------------------------------------------------------------
    run_names = args.run_name or [
        p.name
        for p in paths.experiment_dir.iterdir()
        if p.is_dir()
        and p.name
        not in (
            "hpo_trials",
            "validation_runs",
            "final_test_once",
        )
    ]

    for run_name in run_names:
        upload_run(
            session,
            paths,
            run_name,
        )

    logger.info("Upload complete.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
