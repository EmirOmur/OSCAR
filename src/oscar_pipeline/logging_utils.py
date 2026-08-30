"""Logging helpers: stdlib logger setup + mmcv/mmdetection text-log parsing.

The parsing functions are a faithful port of the notebook's log-scraping cell
(the one that turns mmdet's plain-text training log into per-metric tables
later batch-uploaded to MLflow). We keep them here, framework-agnostic, so
``scripts/train.py``, ``scripts/upload_mlflow.py`` and
``scripts/posthoc_analysis.py`` can all reuse the same parser instead of each
re-implementing the regex.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

TRAIN_LINE_RE = re.compile(r"Epoch\s*\[(\d+)\]\[(\d+)/(\d+)\](.*?)(?=\n|$)")
VALIDATION_LINE_RE = re.compile(r"Epoch\(val\)\s*\[(\d+)\]\[(\d+)\](.*?)(?=\n|$)")
METRIC_TOKEN_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*):\s*(nan|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)
VALIDATION_METRIC_TOKEN_RE = re.compile(
    r"(NoCoAP\d+|mNoCoAP):\s*(nan|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)


def setup_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Stdlib logger that always streams to stdout (Docker-friendly, live logs)."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def _to_float(raw: str) -> float:
    return float("nan") if raw == "nan" else float(raw)


def parse_training_log(log_path: Path) -> list[dict[str, float]]:
    """Parse mmdet's ``Epoch [e][i/n] key: value ...`` lines into row dicts.

    Every ``key: value`` token on the line is captured generically (mirrors
    the notebook's approach), so this naturally picks up ``lr``, ``loss``,
    ``loss_coarse_cls``, ``loss_coarse_bbox``, ``loss_refine_cls``,
    ``loss_refine_bbox``, ``loss_refine_noco``, ``time``, ``data_time`` and
    ``memory`` without hardcoding the field list.
    """
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, float]] = []
    for match in TRAIN_LINE_RE.finditer(text):
        epoch, iteration, iters_per_epoch, rest = match.groups()
        epoch_i, iter_i, iters_per_epoch_i = int(epoch), int(iteration), int(iters_per_epoch)
        row: dict[str, float] = {
            "epoch": epoch_i,
            "iteration": iter_i,
            "iterations_per_epoch": iters_per_epoch_i,
            "global_step": (epoch_i - 1) * iters_per_epoch_i + iter_i,
        }
        for key, value in METRIC_TOKEN_RE.findall(rest):
            row[key] = _to_float(value)
        rows.append(row)
    return rows


def parse_validation_log(log_path: Path) -> list[dict[str, float]]:
    """Parse mmdet's ``Epoch(val) [e][n] NoCoAP10: x ... mNoCoAP: y`` lines."""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, float]] = []
    for match in VALIDATION_LINE_RE.finditer(text):
        epoch, validation_iteration, rest = match.groups()
        row: dict[str, float] = {
            "epoch": int(epoch),
            "validation_iteration": int(validation_iteration),
        }
        for key, value in VALIDATION_METRIC_TOKEN_RE.findall(rest):
            row[key] = _to_float(value)
        rows.append(row)
    return rows


NOCOAP_TUPLE_RE = re.compile(r"\(['\"]NoCoAP(\d+)['\"]\s*,\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)")
MNOCOAP_PATTERNS = (
    re.compile(
        r"(?:current|best)\s+eval_results\[['\"]mNoCoAP['\"]\]\s*:\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    ),
    re.compile(r"['\"]mNoCoAP['\"]\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"),
    re.compile(r"\bmNoCoAP\b\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"),
)


def parse_final_evaluation(log_text: str) -> dict[str, float]:
    """Parse a one-shot ``tools/test_det.py`` evaluation log into a metric dict."""
    metrics: dict[str, float] = {}
    for threshold, value in NOCOAP_TUPLE_RE.findall(log_text):
        metrics[f"NoCoAP{threshold}"] = float(value)
    matches: list[str] = []
    for pattern in MNOCOAP_PATTERNS:
        matches.extend(pattern.findall(log_text))
    if matches:
        metrics["mNoCoAP"] = float(matches[-1])
    return metrics
