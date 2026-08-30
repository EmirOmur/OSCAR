"""Early stopping on ``validation/mNoCoAP`` (spec section 6.A).

The original notebook always trained a fixed ``max_epochs=12`` (baseline) or
however many HPO/final epochs were hardcoded — there was no early stopping.
This module adds it as new, independently testable logic: a small state
machine that a training loop (or an mmcv hook, see
:mod:`oscar_pipeline.mmdet_hooks`) feeds one ``(epoch, metric)`` pair at a
time. It never imports torch/mmcv so it can be unit tested without the full
deep-learning stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class EarlyStoppingConfig:
    metric_name: str = "validation/mNoCoAP"
    mode: str = "max"  # "max" or "min"
    patience: int = 3
    min_delta: float = 0.001
    min_epochs: int = 4
    max_epochs: int = 30

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {self.mode!r}")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")
        if self.min_epochs < 1:
            raise ValueError("min_epochs must be >= 1")
        if self.max_epochs < self.min_epochs:
            raise ValueError("max_epochs must be >= min_epochs")


@dataclass
class EarlyStoppingStep:
    epoch: int
    metric_value: float
    is_best: bool
    should_stop: bool
    reason: str | None
    best_epoch: int
    best_value: float
    num_bad_epochs: int


class EarlyStopping:
    """Stateful, resumable early-stopping tracker.

    Usage::

        stopper = EarlyStopping(EarlyStoppingConfig())
        for epoch, metric in training_loop:
            step = stopper.step(epoch, metric)
            if step.should_stop:
                break
    """

    def __init__(
        self,
        config: EarlyStoppingConfig | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or EarlyStoppingConfig()
        self.best_value: float = -math.inf if self.config.mode == "max" else math.inf
        self.best_epoch: int = -1
        self.num_bad_epochs: int = 0
        self.stopped: bool = False
        self.stop_reason: str | None = None
        self.history: list[EarlyStoppingStep] = []
        if state is not None:
            self.load_state_dict(state)

    def _improved(self, metric_value: float) -> bool:
        if self.config.mode == "max":
            return metric_value > (self.best_value + self.config.min_delta)
        return metric_value < (self.best_value - self.config.min_delta)

    def check_nan_loss(self, loss_value: float) -> str | None:
        """Call every training iteration. Returns a stop reason, or None."""
        if loss_value is None:
            return None
        if isinstance(loss_value, float) and (
            math.isnan(loss_value) or math.isinf(loss_value)
        ):
            self.stopped = True
            self.stop_reason = "nan_or_inf_loss"
            return self.stop_reason
        return None

    def step(self, epoch: int, metric_value: float) -> EarlyStoppingStep:
        if self.stopped:
            raise RuntimeError("step() called after early stopping already triggered")

        if metric_value is None or (
            isinstance(metric_value, float) and math.isnan(metric_value)
        ):
            self.stopped = True
            self.stop_reason = "nan_validation_metric"
            result = EarlyStoppingStep(
                epoch=epoch,
                metric_value=float("nan"),
                is_best=False,
                should_stop=True,
                reason=self.stop_reason,
                best_epoch=self.best_epoch,
                best_value=self.best_value,
                num_bad_epochs=self.num_bad_epochs,
            )
            self.history.append(result)
            return result

        is_best = self._improved(metric_value)
        if is_best:
            self.best_value = metric_value
            self.best_epoch = epoch
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        should_stop = False
        reason: str | None = None

        if epoch < self.config.min_epochs:
            # Grace period: never stop before min_epochs, regardless of patience.
            should_stop = False
        elif self.num_bad_epochs >= self.config.patience:
            should_stop = True
            reason = "patience_exceeded"
        elif epoch >= self.config.max_epochs:
            should_stop = True
            reason = "max_epochs_reached"

        if should_stop:
            self.stopped = True
            self.stop_reason = reason

        result = EarlyStoppingStep(
            epoch=epoch,
            metric_value=metric_value,
            is_best=is_best,
            should_stop=should_stop,
            reason=reason,
            best_epoch=self.best_epoch,
            best_value=self.best_value,
            num_bad_epochs=self.num_bad_epochs,
        )
        self.history.append(result)
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "metric_name": self.config.metric_name,
                "mode": self.config.mode,
                "patience": self.config.patience,
                "min_delta": self.config.min_delta,
                "min_epochs": self.config.min_epochs,
                "max_epochs": self.config.max_epochs,
            },
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "num_bad_epochs": self.num_bad_epochs,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "history": [
                {
                    "epoch": s.epoch,
                    "metric_value": s.metric_value,
                    "is_best": s.is_best,
                    "should_stop": s.should_stop,
                    "reason": s.reason,
                }
                for s in self.history
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        config = state.get("config")
        if config:
            self.config = EarlyStoppingConfig(**config)
        self.best_value = state.get(
            "best_value", -math.inf if self.config.mode == "max" else math.inf
        )
        self.best_epoch = state.get("best_epoch", -1)
        self.num_bad_epochs = state.get("num_bad_epochs", 0)
        self.stopped = state.get("stopped", False)
        self.stop_reason = state.get("stop_reason")
        self.history = [
            EarlyStoppingStep(
                epoch=item["epoch"],
                metric_value=item["metric_value"],
                is_best=item["is_best"],
                should_stop=item["should_stop"],
                reason=item.get("reason"),
                best_epoch=self.best_epoch,
                best_value=self.best_value,
                num_bad_epochs=self.num_bad_epochs,
            )
            for item in state.get("history", [])
        ]
