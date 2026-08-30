"""Checkpoint validation, selection, promotion and metadata (spec section 8).

Ported from the notebook's ``checkpoint_utils.py`` (``epoch_number``,
``validate_checkpoint``, ``select_checkpoint``, ``promote``) and extended
with the richer metadata schema and NaN/Inf tensor check the project spec
requires. ``torch`` is imported lazily so this module — and the pure
epoch/selection-logic parts of it — stay importable (and unit-testable) on a
machine that never installed torch/mmcv.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CANONICAL_NAMES = (
    "last.pth",
    "best_mnocoap.pth",
    "early_stop.pth",
    "elbow_selected.pth",
    "final_selected.pth",
)

_BEST_EPOCH_RE = re.compile(r"best_mNoCoAP_epoch_(\d+)")
_EPOCH_RE = re.compile(r"epoch_(\d+)")


def _load_torch():
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise RuntimeError(
            "PyTorch is required for this operation but is not installed in "
            "this environment. Run inside the project Docker image."
        ) from exc
    return torch


def epoch_number(path: Path | str) -> int:
    name = Path(path).name
    match = _BEST_EPOCH_RE.search(name) or _EPOCH_RE.search(name)
    return int(match.group(1)) if match else -1


@dataclass
class CheckpointMetadata:
    epoch: int | None = None
    global_step: int | None = None
    validation_mnocoap: float | None = None
    nocoap_10_90: dict[str, float] = field(default_factory=dict)
    train_loss: float | None = None
    learning_rate: float | None = None
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    git_commit: str | None = None
    docker_image_tag: str | None = None
    dependency_versions: dict[str, str] = field(default_factory=dict)
    dataset_split_hash: str | None = None
    random_seed: int | None = None
    selection_strategy: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_checkpoint(path: Path | str) -> dict[str, Any]:
    """Validate a ``.pth`` file. Raises on the first structural problem found.

    Checks, in order: file exists; file is not suspiciously small (<1 MiB,
    catches truncated/failed writes); loads with ``torch.load``; is a dict;
    contains ``state_dict``; no NaN/Inf values inside any tensor in
    ``state_dict``; reports whether optimizer state is present.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"Checkpoint suspiciously small: {path}")

    torch = _load_torch()
    obj = torch.load(str(path), map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"Checkpoint is not a dict: {path}")
    if "state_dict" not in obj:
        raise KeyError(f"state_dict missing from checkpoint: {path}")

    nan_or_inf_keys: list[str] = []
    for key, tensor in obj["state_dict"].items():
        if hasattr(tensor, "isnan") and hasattr(tensor, "isinf"):
            if bool(tensor.isnan().any()) or bool(tensor.isinf().any()):
                nan_or_inf_keys.append(key)
    if nan_or_inf_keys:
        raise RuntimeError(
            f"Checkpoint contains NaN/Inf tensors in: {nan_or_inf_keys[:5]}"
            f"{'...' if len(nan_or_inf_keys) > 5 else ''} ({path})"
        )

    return {
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1024**2, 3),
        "keys": sorted(obj.keys()),
        "state_dict_items": len(obj["state_dict"]),
        "epoch": obj.get("meta", {}).get("epoch"),
        "has_optimizer_state": "optimizer" in obj and bool(obj["optimizer"]),
        "nan_or_inf_tensors": nan_or_inf_keys,
    }


def select_checkpoint(work_dir: Path | str, prefer_best: bool = True) -> Path | None:
    work_dir = Path(work_dir)
    if prefer_best:
        candidates = [
            p for p in work_dir.glob("best_mNoCoAP_epoch_*.pth") if epoch_number(p) >= 0
        ]
        if candidates:
            return max(candidates, key=epoch_number)
    candidates = [p for p in work_dir.glob("epoch_*.pth") if epoch_number(p) >= 0]
    return max(candidates, key=epoch_number) if candidates else None


def promote(
    source: Path | str,
    destination: Path | str,
    metadata: CheckpointMetadata | None = None,
    metadata_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate ``source``, atomically copy it to ``destination``, write metadata."""
    source = Path(source)
    destination = Path(destination)
    validate_checkpoint(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, tmp)
    validate_checkpoint(tmp)  # re-validate the copy before it becomes canonical
    tmp.replace(destination)

    promoted = validate_checkpoint(destination)
    promoted["source"] = str(source)

    if metadata_path is not None:
        meta_dict = metadata.as_dict() if metadata is not None else {}
        meta_dict.update({"checkpoint": promoted})
        Path(metadata_path).write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")

    return promoted


def get_git_commit(repo_dir: Path | str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None
