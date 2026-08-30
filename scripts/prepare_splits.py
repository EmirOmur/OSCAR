#!/usr/bin/env python
"""Generate a leakage-safe HPO train/validation split from ``trainval_full``.

Ported from the notebook's split-generation cell: an 80/20
``sklearn.train_test_split`` (seeded, shuffled) of the deduplicated
``trainval_full`` IDs, with hard asserts that train/val/test never overlap.
The protected ``test_full`` split is never touched or sampled from — it is
reserved exclusively for the one-time final evaluation (spec section 7).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.logging_utils import setup_logger  # noqa: E402

logger = setup_logger("prepare_splits")


def read_ids(path: Path) -> list:
    return Path(path).read_text(encoding="utf-8").split()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainval-full", required=True, help="Path to trainval_full.txt")
    parser.add_argument("--test-full", required=True, help="Path to test_full.txt (never sampled)")
    parser.add_argument("--out-dir", required=True, help="Output directory for the hpo/ split files")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from sklearn.model_selection import train_test_split  # type: ignore

    trainval_ids = read_ids(args.trainval_full)
    test_ids = read_ids(args.test_full)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_file = out_dir / "train_hpo.txt"
    val_file = out_dir / "val_hpo.txt"

    train_hpo, val_hpo = train_test_split(
        sorted(set(trainval_ids)),
        test_size=args.val_fraction,
        random_state=args.seed,
        shuffle=True,
    )

    train_file.write_text("\n".join(train_hpo) + "\n", encoding="utf-8")
    val_file.write_text("\n".join(val_hpo) + "\n", encoding="utf-8")

    assert not (set(train_hpo) & set(val_hpo)), "train/val overlap"
    assert not (set(train_hpo) & set(test_ids)), "train/test leakage"
    assert not (set(val_hpo) & set(test_ids)), "val/test leakage"

    logger.info("HPO train: %d, HPO val: %d, protected test: %d", len(train_hpo), len(val_hpo), len(test_ids))
    logger.info("Wrote %s and %s", train_file, val_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
