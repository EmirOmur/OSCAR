"""MLflow/DagsHub logging with a local file-store fallback (spec section 9).

Ported from the notebook's three separate upload cells (``oscar-complete-
experiment-artifacts`` full-artifact upload, the ``MlflowClient.log_batch``
train/validation curve backfill, and the retrying final-test-metric upload),
consolidated into one coherent client used consistently by every script
instead of three slightly-inconsistent one-off subprocess scripts. Run-type
differentiation is done via the ``run_type`` tag (``train``, ``hpo_trial``,
``final_test``, ``posthoc``) rather than three different experiment names,
per the project spec's single integrated metric/tag list — see
migration_report.md for the rationale.

Design requirement from the spec: "MLflow bağlantısı yoksa eğitim
çökmemeli" (training must not crash if MLflow is unreachable). This module
enforces that by falling back to a local ``file://`` tracking store under
``OUTPUT_ROOT/experiments/mlruns`` whenever a remote ``MLFLOW_TRACKING_URI``
is not configured, or whenever connecting to a configured remote fails.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Iterable

from .logging_utils import setup_logger
from .paths import ProjectPaths

logger = setup_logger("oscar_pipeline.mlflow_utils")


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class MLflowSession:
    """A single configured MLflow client, remote-with-local-fallback."""

    def __init__(self, paths: ProjectPaths | None = None) -> None:
        self.paths = paths or ProjectPaths.from_env()
        self.enabled = True
        self.using_remote = False
        self.tracking_uri = ""
        self._mlflow = None
        self._configure()

    def _local_uri(self) -> str:
        local_dir = self.paths.experiment_dir / "mlruns"
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir.resolve().as_uri()

    def _configure(self) -> None:
        try:
            import mlflow  # type: ignore
        except ImportError:
            logger.warning("mlflow is not installed; MLflow logging is disabled.")
            self.enabled = False
            return

        self._mlflow = mlflow
        remote_uri = self.paths.mlflow_tracking_uri
        if remote_uri:
            try:
                mlflow.set_tracking_uri(remote_uri)
                mlflow.set_experiment(self.paths.mlflow_experiment_name)
                self.tracking_uri = remote_uri
                self.using_remote = True
                logger.info("MLflow tracking to remote URI: %s", remote_uri)
                return
            except Exception as exc:  # pragma: no cover - network-dependent
                logger.warning(
                    "Could not reach remote MLflow tracking URI (%s); "
                    "falling back to local file store. Error: %r",
                    remote_uri,
                    exc,
                )

        local_uri = self._local_uri()
        mlflow.set_tracking_uri(local_uri)
        mlflow.set_experiment(self.paths.mlflow_experiment_name)
        self.tracking_uri = local_uri
        self.using_remote = False
        logger.info("MLflow tracking to local file store: %s", local_uri)

    def start_run(self, run_name: str, tags: dict[str, str] | None = None):
        if not self.enabled:
            return _NullRunContext()
        run = self._mlflow.start_run(run_name=run_name)
        if tags:
            self._mlflow.set_tags(tags)
        return run

    def end_run(self) -> None:
        if self.enabled:
            self._mlflow.end_run()

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled:
            return
        for key, value in params.items():
            try:
                self._mlflow.log_param(key, value)
            except Exception as exc:  # pragma: no cover - network-dependent
                logger.warning("log_param(%s) failed: %r", key, exc)

    def set_tags(self, tags: dict[str, str]) -> None:
        if not self.enabled:
            return
        try:
            self._mlflow.set_tags(tags)
        except Exception as exc:  # pragma: no cover
            logger.warning("set_tags failed: %r", exc)

    def log_metric_with_retry(
        self, name: str, value: float, step: int = 0, max_retries: int = 5
    ) -> bool:
        if not self.enabled or not _finite(value):
            return False
        for attempt in range(1, max_retries + 1):
            try:
                self._mlflow.log_metric(name, float(value), step=int(step))
                return True
            except Exception as exc:  # pragma: no cover - network-dependent
                logger.warning(
                    "log_metric(%s) attempt %d/%d failed: %r",
                    name,
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    time.sleep(min(2**attempt, 30))
        logger.error("log_metric(%s) failed after %d attempts; continuing.", name, max_retries)
        return False

    def log_metrics_batch(
        self,
        run_id: str,
        metric_name: str,
        points: Iterable[tuple[int, float]],
        batch_size: int = 500,
        max_retries: int = 5,
    ) -> int:
        """Time-series batch logging via ``MlflowClient.log_batch`` (train/val curves)."""
        if not self.enabled:
            return 0
        from mlflow.entities import Metric  # type: ignore
        from mlflow.tracking import MlflowClient  # type: ignore

        timestamp_ms = int(time.time() * 1000)
        metrics: list[Metric] = [
            Metric(key=metric_name, value=float(value), timestamp=timestamp_ms, step=int(step))
            for step, value in points
            if _finite(value) and _finite(step)
        ]
        if not metrics:
            return 0

        client = MlflowClient()
        logged = 0
        for start in range(0, len(metrics), batch_size):
            batch = metrics[start : start + batch_size]
            for attempt in range(1, max_retries + 1):
                try:
                    client.log_batch(run_id=run_id, metrics=batch, params=[], tags=[])
                    logged += len(batch)
                    break
                except Exception as exc:  # pragma: no cover - network-dependent
                    logger.warning(
                        "log_batch(%s) attempt %d/%d failed: %r",
                        metric_name,
                        attempt,
                        max_retries,
                        exc,
                    )
                    if attempt < max_retries:
                        time.sleep(min(2**attempt, 30))
                    else:
                        raise RuntimeError(f"{metric_name} could not be uploaded.") from exc
        return logged

    def log_artifact_with_retry(
        self, path: Path | str, artifact_path: str | None = None, max_retries: int = 5
    ) -> bool:
        if not self.enabled:
            return False
        path = Path(path)
        if not path.exists():
            logger.info("Artifact not found, skipping: %s", path)
            return False
        for attempt in range(1, max_retries + 1):
            try:
                self._mlflow.log_artifact(str(path), artifact_path=artifact_path)
                return True
            except Exception as exc:  # pragma: no cover - network-dependent
                logger.warning(
                    "log_artifact(%s) attempt %d/%d failed: %r",
                    path,
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    time.sleep(min(2**attempt, 30))
        logger.error("log_artifact(%s) failed after %d attempts.", path, max_retries)
        return False

    def log_folder(self, folder: Path | str, artifact_path: str | None = None) -> bool:
        if not self.enabled:
            return False
        folder = Path(folder)
        if not folder.is_dir() or not any(folder.rglob("*")):
            logger.info("Folder missing/empty, skipping: %s", folder)
            return False
        try:
            self._mlflow.log_artifacts(str(folder), artifact_path=artifact_path)
            return True
        except Exception as exc:  # pragma: no cover - network-dependent
            logger.warning("log_artifacts(%s) failed: %r", folder, exc)
            return False


class _NullRunContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False
