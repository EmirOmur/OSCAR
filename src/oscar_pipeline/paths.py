"""Environment-variable-driven path management.

Replaces the notebook's hardcoded `/content/drive/MyDrive/OSCAR_HPO` (Google
Drive) tree. Every path below has a sane default under the container's
`/workspace` mount but can be overridden by the corresponding environment
variable, per project spec section 5. Nothing here ever hardcodes `/content`,
`/workspace`, or a user's home directory as the *only* option.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


class ProjectPaths:
    """Resolves all pipeline directories from environment variables.

    Instantiate once (``PATHS = ProjectPaths()``) or call
    :meth:`ProjectPaths.from_env` explicitly when environment variables may
    change between calls (e.g. in tests).
    """

    def __init__(self) -> None:
        self.project_root = _env_path("PROJECT_ROOT", "/workspace")
        self.data_root = _env_path("DATA_ROOT", str(self.project_root / "data"))
        self.sirst_root = _env_path("SIRST_ROOT", str(self.data_root / "SIRST-V2"))
        self.output_root = _env_path("OUTPUT_ROOT", str(self.project_root / "outputs"))
        self.checkpoint_dir = _env_path(
            "CHECKPOINT_DIR", str(self.output_root / "checkpoints")
        )
        self.experiment_dir = _env_path(
            "EXPERIMENT_DIR", str(self.output_root / "experiments")
        )
        self.log_dir = _env_path("LOG_DIR", str(self.output_root / "logs"))
        self.report_dir = _env_path("REPORT_DIR", str(self.output_root / "reports"))
        self.prediction_dir = _env_path(
            "PREDICTION_DIR", str(self.output_root / "predictions")
        )
        self.visualization_dir = _env_path(
            "VISUALIZATION_DIR", str(self.output_root / "visualizations")
        )
        self.runs_dir = _env_path("RUNS_DIR", str(self.output_root / "runs"))

        self.splits_dir = self.sirst_root / "splits"
        self.hpo_split_dir = self.splits_dir / "hpo"
        self.clean_split_dir = self.splits_dir / "leakage_clean"

        self.configs_dir = _env_path(
            "CONFIGS_DIR", str(self.project_root / "configs")
        )
        self.repo_dir = _env_path(
            "OPEN_DEEPINFRARED_DIR", "/opt/open-deepinfrared"
        )

        self.mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        self.mlflow_tracking_username = os.environ.get("MLFLOW_TRACKING_USERNAME", "")
        self.mlflow_tracking_password = os.environ.get("MLFLOW_TRACKING_PASSWORD", "")
        self.mlflow_experiment_name = os.environ.get(
            "MLFLOW_EXPERIMENT_NAME", "OSCAR HPO"
        )

    @classmethod
    def from_env(cls) -> ProjectPaths:
        return cls()

    def ensure_output_dirs(self) -> None:
        """Create every writable output directory (idempotent)."""
        for path in (
            self.output_root,
            self.checkpoint_dir,
            self.experiment_dir,
            self.log_dir,
            self.report_dir,
            self.prediction_dir,
            self.visualization_dir,
            self.runs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        return {
            "PROJECT_ROOT": str(self.project_root),
            "DATA_ROOT": str(self.data_root),
            "SIRST_ROOT": str(self.sirst_root),
            "OUTPUT_ROOT": str(self.output_root),
            "CHECKPOINT_DIR": str(self.checkpoint_dir),
            "EXPERIMENT_DIR": str(self.experiment_dir),
            "LOG_DIR": str(self.log_dir),
            "REPORT_DIR": str(self.report_dir),
            "PREDICTION_DIR": str(self.prediction_dir),
            "VISUALIZATION_DIR": str(self.visualization_dir),
            "RUNS_DIR": str(self.runs_dir),
            "CONFIGS_DIR": str(self.configs_dir),
            "OPEN_DEEPINFRARED_DIR": str(self.repo_dir),
        }


def get_paths() -> ProjectPaths:
    """Convenience factory — re-reads environment variables on every call."""
    return ProjectPaths.from_env()
