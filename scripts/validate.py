#!/usr/bin/env python
"""Run validation-set evaluation (mNoCoAP + NoCoAP10-90) for a checkpoint.

Per spec section 7: the primary validation signal is mNoCoAP, computed by
mmdet's own inference-based evaluator (``tools/test_det.py --eval mNoCoAP``)
— exactly what runs automatically each epoch during ``scripts/train.py``.
This script lets you re-run that same evaluation standalone against any
checkpoint/split (e.g. to re-check a promoted checkpoint, or a non-final
epoch).

If ``--compute-loss`` is passed, it ALSO computes a genuine validation loss
via a separate ``return_loss=True`` forward pass (the same code path used
during training, just without backprop) over the validation set. This
number is explicitly NOT the same thing as the inference metric, and is
reported under a clearly distinct key (``validation/loss_total``) — the
project never fabricates a validation loss when this flag is not passed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.checkpointing import validate_checkpoint  # noqa: E402
from oscar_pipeline.logging_utils import parse_final_evaluation, setup_logger  # noqa: E402
from oscar_pipeline.metrics import VALIDATION_METRIC_MAP  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("validate")


def run_inference_evaluation(
    repo_dir: Path, config_path: Path, checkpoint_path: Path, work_dir: Path
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "validation_eval.log"
    command = [
        sys.executable, str(repo_dir / "tools" / "test_det.py"),
        str(config_path), str(checkpoint_path),
        "--eval", "mNoCoAP",
        "--work-dir", str(work_dir),
        "--out", str(work_dir / "predictions.pkl"),
    ]
    logger.info("Running: %s", " ".join(command))
    with open(log_path, "w", encoding="utf-8") as log_file:
        result = subprocess.run(command, cwd=str(repo_dir), stdout=log_file, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"Validation evaluation failed (exit={result.returncode}); see {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    return parse_final_evaluation(log_text)


def compute_validation_loss(config_path: Path, checkpoint_path: Path) -> float:
    """Genuine ``return_loss=True`` forward pass — distinct from the inference metric."""
    import torch  # type: ignore
    from mmcv import Config  # type: ignore
    from mmcv.parallel import MMDataParallel  # type: ignore
    from mmcv.runner import load_checkpoint  # type: ignore
    from mmdet.datasets import build_dataloader, build_dataset  # type: ignore
    from mmdet.models import build_detector  # type: ignore

    cfg = Config.fromfile(str(config_path))
    dataset = build_dataset(cfg.data.val, dict(test_mode=False))  # test_mode=False keeps gt for loss
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=cfg.data.workers_per_gpu, dist=False, shuffle=False
    )
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MMDataParallel(model.to(device), device_ids=[0] if device == "cuda" else None)
    model.eval()

    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for data in data_loader:
            losses = model(return_loss=True, **data)
            loss_value = sum(v.mean() if hasattr(v, "mean") else v for v in losses.values() if "loss" in str(v))
            total_loss += float(loss_value)
            batches += 1
    return total_loss / batches if batches else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Generated mmdet config path")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--compute-loss", action="store_true")
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    validate_checkpoint(args.checkpoint)  # fail fast on a corrupt checkpoint

    work_dir = paths.experiment_dir / "validation_runs" / Path(args.checkpoint).stem
    raw_metrics = run_inference_evaluation(paths.repo_dir, Path(args.config), Path(args.checkpoint), work_dir)

    result = {"raw": raw_metrics}
    for source_key, metric_name in VALIDATION_METRIC_MAP.items():
        if source_key in raw_metrics:
            result[metric_name] = raw_metrics[source_key]

    if args.compute_loss:
        loss = compute_validation_loss(Path(args.config), Path(args.checkpoint))
        result["validation/loss_total"] = loss
        logger.info(
            "validation/loss_total=%.6f (distinct from the mNoCoAP inference metric above)", loss
        )

    out_path = Path(args.out) if args.out else work_dir / "validation_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out_path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
