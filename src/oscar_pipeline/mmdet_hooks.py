"""mmcv ``Hook`` that wires :class:`oscar_pipeline.early_stopping.EarlyStopping`
into mmdetection's ``EpochBasedRunner``.

mmcv 1.7 / mmdetection 2.25 (the pinned versions here — see
environment_manifest.json) ship no early-stopping hook for detection
runners; the notebook's baseline/HPO/final training all ran a hardcoded
``max_epochs``. This hook is new code added to satisfy spec section 6.A: it
reads ``validation/mNoCoAP`` from ``runner.log_buffer.output`` after each
evaluation epoch (mmdet's ``EvalHook`` writes the metric there), feeds it to
an :class:`EarlyStopping` instance, and — if triggered — truncates the
runner's remaining epochs by setting ``runner._max_epochs = runner.epoch``
(the standard mmcv-runner trick for a graceful early exit: the current
epoch's own post-epoch hooks, including checkpoint saving, still run to
completion first).

This module is only imported when a generated training config references
it (``custom_hooks = [dict(type="EarlyStoppingHook", ...)]``), and mmcv must
be installed for the ``@HOOKS.register_module()`` decorator to work — that
is only true inside the project Docker image, never on this Windows dev
machine, so importing this module without mmcv installed raises a clear
``ImportError`` rather than failing silently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mmcv.runner import HOOKS, Hook  # type: ignore

from .early_stopping import EarlyStopping, EarlyStoppingConfig


@HOOKS.register_module()
class EarlyStoppingHook(Hook):
    def __init__(
        self,
        metric_name: str = "mNoCoAP",
        mode: str = "max",
        patience: int = 3,
        min_delta: float = 0.001,
        min_epochs: int = 4,
        max_epochs: int = 30,
        metadata_path: str | None = None,
    ) -> None:
        self.metric_key = metric_name
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.stopper = EarlyStopping(
            EarlyStoppingConfig(
                metric_name=f"validation/{metric_name}",
                mode=mode,
                patience=patience,
                min_delta=min_delta,
                min_epochs=min_epochs,
                max_epochs=max_epochs,
            )
        )

    def before_run(self, runner) -> None:
        """Restore prior patience/best-value state on ``--resume`` (README
        section 13 promises this survives a restart; without this, a fresh
        ``EarlyStopping`` instance would silently reset best_value/
        num_bad_epochs/history to their initial defaults every time
        ``train_det.py`` is re-invoked, defeating the point of patience
        tracking across a resumed run)."""
        if self.metadata_path is None or not self.metadata_path.exists():
            return
        try:
            state = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.stopper.load_state_dict(state)
            runner.logger.info(
                "EarlyStoppingHook: resumed state from %s (best=%.6f at epoch %d, bad_epochs=%d)",
                self.metadata_path,
                self.stopper.best_value,
                self.stopper.best_epoch,
                self.stopper.num_bad_epochs,
            )
        except Exception as exc:  # noqa: BLE001 - a corrupt/partial metadata file must not crash training
            runner.logger.warning(
                "EarlyStoppingHook: failed to resume state from %s: %r", self.metadata_path, exc
            )

    def after_train_iter(self, runner) -> None:
        loss = runner.log_buffer.output.get("loss")
        if loss is None:
            return
        try:
            loss_value = float(loss)
        except (TypeError, ValueError):
            return
        reason = self.stopper.check_nan_loss(loss_value)
        if reason:
            runner.logger.warning(
                "EarlyStoppingHook: %s detected at iter %d; stopping training safely.",
                reason,
                runner.iter,
            )
            self._write_metadata(runner, reason)
            runner._max_epochs = runner.epoch + 1  # let this epoch's hooks flush, then stop
            runner.should_stop = True

    def after_train_epoch(self, runner) -> None:
        metric_value = runner.log_buffer.output.get(self.metric_key)
        if metric_value is None:
            # No evaluation ran this epoch (evaluation.interval > 1) — nothing to do.
            return
        epoch = runner.epoch  # 0-indexed; already incremented past the finished epoch
        step = self.stopper.step(epoch, float(metric_value))
        runner.logger.info(
            "EarlyStoppingHook: epoch=%d %s=%.6f best=%.6f (epoch %d) bad_epochs=%d",
            epoch,
            self.stopper.config.metric_name,
            step.metric_value,
            step.best_value,
            step.best_epoch,
            step.num_bad_epochs,
        )
        self._write_metadata(runner, step.reason)
        if step.should_stop:
            runner.logger.warning(
                "EarlyStoppingHook: stopping — reason=%s (best epoch=%d, best=%.6f)",
                step.reason,
                step.best_epoch,
                step.best_value,
            )
            runner._max_epochs = runner.epoch

    def _write_metadata(self, runner, reason: str | None) -> None:
        if self.metadata_path is None:
            return
        payload: dict[str, Any] = self.stopper.state_dict()
        payload["stop_reason"] = reason
        payload["current_epoch"] = runner.epoch
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
