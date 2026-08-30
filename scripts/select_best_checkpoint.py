#!/usr/bin/env python
"""Select the final checkpoint (spec section 6): best_metric / early_stopping / elbow.

Computes all four reference points from a training run's validation curve —
``best_metric_epoch``, ``early_stopping_epoch``, ``elbow_epoch``,
``last_epoch`` — with their checkpoint paths and selection rationale, plots
them on the validation/mNoCoAP curve, and promotes the checkpoint chosen by
``--strategy`` to ``final_selected.pth``.

Per spec section 6.B: elbow detection is an auxiliary, post-hoc analysis
only. The scientifically safe default is ``best_metric`` (global max
validation/mNoCoAP with early stopping already having decided when training
stopped) — never elbow. See README.md's "Early stopping vs. elbow" section
for the reliability caveat on small/noisy curves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline import checkpointing  # noqa: E402
from oscar_pipeline.elbow_selection import find_elbow_epoch  # noqa: E402
from oscar_pipeline.logging_utils import parse_validation_log, setup_logger  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("select_best_checkpoint")


def load_validation_curve(work_dir: Path) -> dict[int, float]:
    curve: dict[int, float] = {}
    for log_path in sorted(work_dir.glob("*.log")):
        for row in parse_validation_log(log_path):
            if "mNoCoAP" in row:
                curve[row["epoch"]] = row["mNoCoAP"]
    return dict(sorted(curve.items()))


def checkpoint_for_epoch(work_dir: Path, epoch: int) -> Path | None:
    best_named = list(work_dir.glob(f"best_mNoCoAP_epoch_{epoch}.pth"))
    if best_named:
        return best_named[0]
    plain = work_dir / f"epoch_{epoch}.pth"
    return plain if plain.exists() else None


def plot_curve(curve: dict[int, float], markers: dict[str, int | None], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(curve.keys())
    values = list(curve.values())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, values, marker="o", label="validation/mNoCoAP")
    colors = {"best_metric": "green", "early_stopping": "orange", "elbow": "purple"}
    for label, epoch in markers.items():
        if epoch is not None and epoch in curve:
            ax.axvline(epoch, color=colors.get(label, "gray"), linestyle="--", alpha=0.7, label=f"{label}={epoch}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation/mNoCoAP")
    ax.set_title("Checkpoint selection")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Training work_dir with epoch checkpoints + logs")
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--strategy", choices=["best_metric", "early_stopping", "elbow"], default="best_metric"
    )
    parser.add_argument("--out", default=None, help="Selection report JSON path")
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    work_dir = Path(args.run_dir)
    curve = load_validation_curve(work_dir)
    if not curve:
        logger.error("No validation/mNoCoAP points found under %s", work_dir)
        return 1

    best_metric_epoch = max(curve, key=curve.get)
    last_epoch = max(curve)

    early_stopping_epoch = None
    es_metadata_path = work_dir / "early_stopping_metadata.json"
    if es_metadata_path.exists():
        es_meta = json.loads(es_metadata_path.read_text(encoding="utf-8"))
        early_stopping_epoch = es_meta.get("best_epoch")

    elbow_result = find_elbow_epoch(list(curve.keys()), list(curve.values()))

    selections = {
        "best_metric_epoch": best_metric_epoch,
        "early_stopping_epoch": early_stopping_epoch,
        "elbow_epoch": elbow_result.elbow_epoch,
        "last_epoch": last_epoch,
    }
    checkpoint_paths = {
        name: str(checkpoint_for_epoch(work_dir, epoch)) if epoch is not None else None
        for name, epoch in selections.items()
    }
    rationale = {
        "best_metric_epoch": f"Global maximum of validation/mNoCoAP ({curve[best_metric_epoch]:.6f}).",
        "early_stopping_epoch": (
            "Best epoch recorded by EarlyStoppingHook before training stopped."
            if early_stopping_epoch is not None
            else "No early_stopping_metadata.json found (early stopping was not enabled for this run)."
        ),
        "elbow_epoch": elbow_result.rationale,
        "last_epoch": "Final epoch trained, regardless of validation performance.",
    }

    plot_path = paths.visualization_dir / args.run_name / "checkpoint_selection.png"
    plot_curve(
        curve,
        {"best_metric": best_metric_epoch, "early_stopping": early_stopping_epoch, "elbow": elbow_result.elbow_epoch},
        plot_path,
    )

    strategy_epoch = selections[f"{args.strategy}_epoch"]
    if strategy_epoch is None:
        logger.error("Selected strategy '%s' has no available epoch; falling back to best_metric.", args.strategy)
        strategy_epoch = best_metric_epoch
        args.strategy = "best_metric"

    source_checkpoint = checkpoint_for_epoch(work_dir, strategy_epoch)
    dest_dir = paths.checkpoint_dir / args.run_name
    dest = dest_dir / "final_selected.pth"
    metadata = checkpointing.CheckpointMetadata(
        epoch=strategy_epoch,
        validation_mnocoap=curve.get(strategy_epoch),
        selection_strategy=args.strategy,
        git_commit=checkpointing.get_git_commit(paths.repo_dir),
    )
    checkpointing.promote(source_checkpoint, dest, metadata, dest_dir / "final_selected.json")

    report = {
        "selections": selections,
        "checkpoint_paths": checkpoint_paths,
        "rationale": rationale,
        "chosen_strategy": args.strategy,
        "chosen_epoch": strategy_epoch,
        "final_selected_checkpoint": str(dest),
        "curve_plot": str(plot_path),
        "validation_curve": curve,
    }
    out_path = Path(args.out) if args.out else paths.report_dir / args.run_name / "checkpoint_selection.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Selected '%s' -> epoch %d -> %s", args.strategy, strategy_epoch, dest)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
