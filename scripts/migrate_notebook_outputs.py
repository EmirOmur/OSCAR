#!/usr/bin/env python
"""Migrate outputs from the old Colab/Drive layout (``OSCAR_HPO/...``) into
this project's ``outputs/`` tree.

If you have artifacts from the original notebook run — e.g. a Google Drive
export containing ``checkpoints/oscar_final_hpo_clean.pth``,
``environment_manifest.json``, ``experiments/hpo_trials/best_trial.json`` —
point ``--source`` at that folder and this script copies everything into the
new, environment-variable-driven ``outputs/`` layout with the new canonical
checkpoint names (spec section 8), without ever deleting the source.

Example (matching the files originally shared for this migration)::

    python scripts/migrate_notebook_outputs.py --source /path/to/OSCAR_HPO \\
        --run-name legacy_final
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.logging_utils import setup_logger  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("migrate_notebook_outputs")

# old Drive filename -> new canonical name, relative to outputs/checkpoints/<run-name>/
CHECKPOINT_RENAME_MAP = {
    "oscar_baseline_clean_epoch12.pth": "last.pth",
    "oscar_hpo_best.pth": "best_mnocoap.pth",
    "oscar_final_hpo_clean.pth": "final_selected.pth",
}


def copy_if_exists(source: Path, destination: Path) -> bool:
    if not source.exists():
        logger.info("Not found, skipping: %s", source)
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        shutil.copy2(source, destination)
    logger.info("Copied %s -> %s", source, destination)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Old OSCAR_HPO root (Drive export)")
    parser.add_argument("--run-name", default="legacy", help="Destination subfolder under outputs/checkpoints")
    args = parser.parse_args()

    source_root = Path(args.source)
    if not source_root.exists():
        logger.error("Source not found: %s", source_root)
        return 1

    paths = ProjectPaths.from_env()
    paths.ensure_output_dirs()

    copy_if_exists(source_root / "environment_manifest.json", paths.project_root / "environment_manifest.json")

    checkpoint_dest_dir = paths.checkpoint_dir / args.run_name
    for old_name, new_name in CHECKPOINT_RENAME_MAP.items():
        old_checkpoint = source_root / "checkpoints" / old_name
        old_metadata = source_root / "checkpoints" / old_name.replace(".pth", ".json")
        copy_if_exists(old_checkpoint, checkpoint_dest_dir / new_name)
        copy_if_exists(old_metadata, checkpoint_dest_dir / new_name.replace(".pth", ".json"))

    copy_if_exists(
        source_root / "experiments" / "hpo_trials" / "best_trial.json",
        paths.experiment_dir / "hpo_trials" / "best_trial.json",
    )
    copy_if_exists(source_root / "optuna", paths.experiment_dir / "legacy_optuna")
    copy_if_exists(source_root / "reports", paths.report_dir / "legacy")
    copy_if_exists(source_root / "visualizations", paths.visualization_dir / "legacy")
    copy_if_exists(source_root / "configs", paths.configs_dir / "legacy")
    copy_if_exists(source_root / "logs", paths.log_dir / "legacy")

    manifest = {
        "source": str(source_root),
        "run_name": args.run_name,
        "checkpoints_migrated": [
            new_name for old_name, new_name in CHECKPOINT_RENAME_MAP.items()
            if (checkpoint_dest_dir / new_name).exists()
        ],
    }
    out_path = paths.report_dir / "migration" / f"{args.run_name}_migration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Migration report written to %s", out_path)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
