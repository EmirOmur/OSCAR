"""Build an mmdetection config from the official OSCAR base config.

Ported from the notebook's ``build_robust_oscar_config.py`` (leaf-field
overrides only — architecture, losses, ``RepeatDataset`` wrapper etc. all
come untouched from the base config) and ``verify_training_gate.py`` (the
hard pre-flight assertions on the official recipe's optimizer/LR/loss
hyperparameters). Shared by ``scripts/train.py`` and ``scripts/run_hpo.py``
so the override logic is defined exactly once.

Requires ``mmcv`` to be importable (only true inside the project Docker
image) — imported lazily so this module can still be imported (e.g. by
``scripts/validate_environment.py``) in environments without mmcv.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class DatasetSplitPaths:
    root: Path
    train_ann_file: Path
    val_ann_file: Path
    test_ann_file: Path


@dataclass
class TrainingOverrides:
    lr: float
    weight_decay: float
    warmup_iters: int
    epochs: int
    batch_size: int
    workers: int = 2
    load_from: str | None = None
    save_best: bool = True
    max_keep_ckpts: int = 3
    checkpoint_interval: int = 1
    early_stopping: dict[str, Any] | None = None


def build_config(
    base_config_path: Path | str,
    output_path: Path | str,
    splits: DatasetSplitPaths,
    overrides: TrainingOverrides,
    work_dir: Path | str,
):
    """Build, dump and return the mmdet ``Config`` object."""
    from mmcv import Config  # type: ignore

    for label, path in (
        ("base", base_config_path),
        ("root", splits.root),
        ("train", splits.train_ann_file),
        ("val", splits.val_ann_file),
        ("test", splits.test_ann_file),
    ):
        if not Path(path).exists():
            raise FileNotFoundError(f"{label}: {path}")

    cfg = Config.fromfile(str(base_config_path))
    root = str(Path(splits.root).resolve()) + "/"

    cfg.data.train.dataset.ann_file = [str(Path(splits.train_ann_file).resolve())]
    cfg.data.train.dataset.img_prefix = [root]
    cfg.data.val.ann_file = str(Path(splits.val_ann_file).resolve())
    cfg.data.val.img_prefix = root
    cfg.data.test.ann_file = str(Path(splits.test_ann_file).resolve())
    cfg.data.test.img_prefix = root

    cfg.data.samples_per_gpu = overrides.batch_size
    cfg.data.workers_per_gpu = overrides.workers

    cfg.optimizer.lr = overrides.lr
    cfg.optimizer.weight_decay = overrides.weight_decay
    cfg.lr_config.warmup_iters = overrides.warmup_iters
    cfg.runner.max_epochs = overrides.epochs

    cfg.work_dir = str(Path(work_dir).resolve())
    cfg.load_from = (
        str(Path(overrides.load_from).resolve()) if overrides.load_from else None
    )
    cfg.resume_from = None
    cfg.auto_resume = False

    cfg.checkpoint_config = dict(
        interval=overrides.checkpoint_interval, max_keep_ckpts=overrides.max_keep_ckpts
    )
    cfg.evaluation = dict(
        interval=1,
        metric="mNoCoAP",
        save_best="mNoCoAP" if overrides.save_best else None,
        rule="greater",
    )

    cfg.custom_imports = dict(imports = ["oscar_pipeline.mmdet_hooks"],allow_failed_imports = False,)

    custom_hooks: list[dict[str, Any]] = list(cfg.get("custom_hooks", []) or [])
    if overrides.early_stopping:
        custom_hooks.append(
            dict(type="EarlyStoppingHook", **overrides.early_stopping)
        )
    cfg.custom_hooks = custom_hooks

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    cfg.dump(str(output_path))
    return Config.fromfile(str(output_path))


# --- Official-recipe hard gate (ported from verify_training_gate.py) ---

OFFICIAL_RECIPE = {
    "optimizer_type": "AdamW",
    "betas": (0.9, 0.999),
    "lr_policy": "poly",
    "warmup": "linear",
    "warmup_ratio": 1e-6,
    "samples_per_gpu": 4,
    "repeat_times": 3,
    "focal_gamma": 3.0,
    "noco_beta": 2.0,
    "noco_loss_weight": 1000.0,
    "official_lr": 0.002,
    "official_weight_decay": 0.05,
    "official_warmup_iters": 1000,
    "official_epochs": 12,
}


def gate(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_official_recipe(cfg, mode: str) -> None:
    """Hard pre-flight checks. Raises ``AssertionError`` on the first violation.

    ``mode`` is ``"official"`` (baseline, from-scratch, official hyperparams),
    ``"hpo"`` (fine-tuning from a checkpoint, hyperparams searched), or
    ``"smoke_test"`` (CI/local CPU smoke test on a synthetic dataset —
    still checks that the architecture/loss/optimizer *type* invariants
    from the official recipe survived config generation, but skips the
    exact numeric official values (lr=0.002, batch=4, epochs=12, ...) since
    a smoke test intentionally uses a tiny batch/epoch count for speed).
    """
    recipe = OFFICIAL_RECIPE
    gate(cfg.optimizer.type == recipe["optimizer_type"], "optimizer type")
    gate(tuple(cfg.optimizer.betas) == recipe["betas"], "AdamW betas")
    gate(cfg.lr_config.policy == recipe["lr_policy"], "poly LR")
    gate(cfg.lr_config.warmup == recipe["warmup"], "linear warmup")
    gate(
        abs(float(cfg.lr_config.warmup_ratio) - recipe["warmup_ratio"]) < 1e-15,
        "warmup ratio",
    )
    gate(int(cfg.data.train.times) == recipe["repeat_times"], "RepeatDataset times")
    head = cfg.model.bbox_head
    gate(float(head.loss_coarse_cls.gamma) == recipe["focal_gamma"], "coarse focal gamma")
    gate(float(head.loss_refine_cls.gamma) == recipe["focal_gamma"], "refine focal gamma")
    gate(float(head.loss_refine_noco.beta) == recipe["noco_beta"], "NoCo beta")
    gate(
        float(head.loss_refine_noco.loss_weight) == recipe["noco_loss_weight"],
        "NoCo loss weight",
    )
    gate("DIoU" in head.loss_coarse_bbox.type, "coarse DIoU")
    gate("DIoU" in head.loss_refine_bbox.type, "refine DIoU")

    if mode == "official":
        gate(int(cfg.data.samples_per_gpu) == recipe["samples_per_gpu"], "batch/GPU 4")
        gate(
            abs(float(cfg.optimizer.lr) - recipe["official_lr"]) < 1e-12, "official LR"
        )
        gate(
            abs(float(cfg.optimizer.weight_decay) - recipe["official_weight_decay"]) < 1e-12,
            "official weight decay",
        )
        gate(
            int(cfg.lr_config.warmup_iters) == recipe["official_warmup_iters"],
            "official warmup_iters",
        )
        gate(int(cfg.runner.max_epochs) == recipe["official_epochs"], "official epochs")
        gate(cfg.load_from is None, "fresh detector, load_from=None")
    elif mode == "hpo":
        gate(cfg.load_from is not None, "HPO fine-tuning checkpoint supplied")
    elif mode == "smoke_test":
        pass  # architecture/loss/optimizer invariants above already checked
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
