"""Per-run experiment tracking.

Every invocation of ``scripts/train.py`` (or any script that opts in) gets
its own run folder under ``RUNS_DIR`` (default ``outputs/runs/<run_id>``,
a bind-mounted host directory — survives the container exiting), containing
everything needed to know exactly what produced a given result:

    outputs/runs/<run_id>/
        config.yaml          - resolved pipeline config actually used
        environment.json     - python/torch/cuda/cudnn/mmcv/mmdet/docker tag
        system_info.json     - CPU/RAM/GPU hardware seen at run start
        git_info.json        - this repo's commit/branch/dirty state
        command.txt           - exact argv the run was launched with
        metrics.csv           - one row per epoch, flat/dynamic columns
        metrics.jsonl         - same data, one JSON object per line
        summary.json          - status, start/end/duration, best metric
        checkpoints/           - (symlink/copy target for canonical checkpoints)
        plots/
        logs/
            run.log            - full tee'd stdout/stderr for this run
        predictions/

This module has no torch/mmcv import at module scope, so it stays usable
from a plain interpreter (e.g. for tests) — GPU/torch details are collected
defensively and simply omitted if unavailable.
"""

from __future__ import annotations

import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import ProjectPaths

_THIS_REPO_ROOT = Path(__file__).resolve().parents[2]


def generate_run_id(experiment_name: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in experiment_name)
    return f"{timestamp}_{safe_name}_{suffix}"


def _run_git(repo_dir: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True, text=True, timeout=10,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def collect_git_info(repo_dir: Path | None = None) -> dict[str, Any]:
    """Commit/branch/dirty state of THIS project's own repository."""
    repo_dir = repo_dir or _THIS_REPO_ROOT
    commit = _run_git(repo_dir, "rev-parse", "HEAD")
    branch = _run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    status = _run_git(repo_dir, "status", "--porcelain")
    remote = _run_git(repo_dir, "config", "--get", "remote.origin.url")
    return {
        "repo_root": str(repo_dir),
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
        "remote_url": remote,
        "available": commit is not None,
    }


def _package_version(module_name: str) -> str | None:
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return None


def collect_environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "docker_image_tag": os.environ.get("DOCKER_IMAGE_TAG"),
        "packages": {
            name: _package_version(name)
            for name in ("torch", "torchvision", "mmcv", "mmdet", "mmseg", "optuna", "mlflow", "numpy")
        },
    }
    try:
        import torch  # type: ignore

        info["torch_cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        info["torch_cuda_version"] = None
        info["cudnn_version"] = None
        info["cuda_available"] = False
    return info


def _read_proc_meminfo_total_kb() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1])
    except (FileNotFoundError, OSError):
        return None
    return None


def collect_system_info() -> dict[str, Any]:
    mem_kb = _read_proc_meminfo_total_kb()
    info: dict[str, Any] = {
        "cpu_model": platform.processor() or platform.uname().processor or "unknown",
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(mem_kb / (1024**2), 2) if mem_kb else None,
        "hostname": platform.node(),
        "device": "cpu",
        "gpus": [],
        "amp_available": False,
    }
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["amp_available"] = True
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info["gpus"].append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
    except ImportError:
        pass
    return info


class _Tee(io.TextIOBase):
    """Duplicates writes to the real stream AND a log file (spec: terminal
    output stays visible while also being captured to logs/run.log)."""

    def __init__(self, real_stream, log_file) -> None:
        self._real_stream = real_stream
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._real_stream.write(data)
        self._real_stream.flush()
        if not self._log_file.closed:
            self._log_file.write(data)
            self._log_file.flush()
        return len(data)

    def flush(self) -> None:
        self._real_stream.flush()
        if not self._log_file.closed:
            self._log_file.flush()

    def close(self) -> None:
        # io.TextIOBase.__del__ calls close() during GC; the underlying
        # streams (real terminal stdout, run.log) are owned and closed
        # elsewhere (RunTracker.finalize / the interpreter), so this is
        # intentionally a no-op rather than closing streams we don't own.
        pass


@dataclass
class RunSummary:
    run_id: str
    experiment_name: str
    status: str = "running"
    started_at: str = ""
    ended_at: str | None = None
    duration_seconds: float | None = None
    best_metric: dict[str, Any] | None = None
    error: str | None = None


class RunTracker:
    def __init__(
        self,
        paths: ProjectPaths,
        experiment_name: str,
        config: dict[str, Any],
        command: list[str] | None = None,
    ) -> None:
        self.paths = paths
        self.run_id = generate_run_id(experiment_name)
        self.run_dir = paths.runs_dir / self.run_id
        for sub in ("checkpoints", "plots", "logs", "predictions"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)

        self._start_time = time.time()
        self.summary = RunSummary(
            run_id=self.run_id,
            experiment_name=experiment_name,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        self._metrics_rows: list[dict[str, Any]] = []
        self._log_file_handle = open(self.run_dir / "logs" / "run.log", "a", encoding="utf-8")

        self._write_json("git_info.json", collect_git_info())
        self._write_json("environment.json", collect_environment_info())
        self._write_json("system_info.json", collect_system_info())
        (self.run_dir / "command.txt").write_text(
            " ".join(command or sys.argv) + "\n", encoding="utf-8"
        )
        self._write_config_yaml(config)
        self._write_summary()

        for line in (f"[run-tracker] run_id={self.run_id}", f"[run-tracker] run_dir={self.run_dir}"):
            print(line)  # not yet tee'd (tee_stdout() starts in track()) -> mirror manually
            self._log_file_handle.write(line + "\n")
        self._log_file_handle.flush()

    def _write_json(self, filename: str, data: dict[str, Any]) -> None:
        (self.run_dir / filename).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def _write_config_yaml(self, config: dict[str, Any]) -> None:
        import yaml

        (self.run_dir / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )

    def _write_summary(self) -> None:
        self._write_json("summary.json", asdict(self.summary))

    @contextmanager
    def tee_stdout(self):
        """Duplicate everything printed inside this block into logs/run.log."""
        original_stdout = sys.stdout
        sys.stdout = _Tee(original_stdout, self._log_file_handle)
        try:
            yield
        finally:
            sys.stdout = original_stdout

    def log_epoch_metrics(self, epoch: int, metrics: dict[str, Any]) -> None:
        row = {"epoch": epoch, "logged_at": datetime.now(timezone.utc).isoformat(), **metrics}
        self._metrics_rows.append(row)
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self._rewrite_metrics_csv()

    def _rewrite_metrics_csv(self) -> None:
        import csv

        if not self._metrics_rows:
            return
        fieldnames = sorted({key for row in self._metrics_rows for key in row})
        # epoch first, everything else alphabetical after it.
        fieldnames = ["epoch"] + [f for f in fieldnames if f != "epoch"]
        with open(self.run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._metrics_rows)

    def finalize(
        self,
        status: str,
        best_metric: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.summary.status = status
        self.summary.ended_at = datetime.now(timezone.utc).isoformat()
        self.summary.duration_seconds = round(time.time() - self._start_time, 3)
        if best_metric is not None:
            self.summary.best_metric = best_metric  # else: keep whatever the
            # caller already set on tracker.summary.best_metric directly
            # before the `with tracker.track():` block exited normally.
        if error is not None:
            self.summary.error = "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            )
        self._write_summary()
        # Print while stdout is still tee'd (finalize() runs inside the
        # `tee_stdout()` block in track()) so this final line is captured in
        # logs/run.log too, THEN close the handle.
        print(f"[run-tracker] status={status} duration={self.summary.duration_seconds}s -> {self.run_dir}")
        self._log_file_handle.close()

    @contextmanager
    def track(self):
        """``with tracker.track():`` — auto-finalizes as completed/failed.

        On any exception: status is written as "failed" with the full
        traceback, existing metrics/checkpoints are left untouched (nothing
        is deleted), and the exception is re-raised so the caller's own
        exit code / error handling still applies.
        """
        with self.tee_stdout():
            try:
                yield self
                self.finalize("completed")
            except BaseException as exc:  # noqa: BLE001 - must catch everything to record status
                self.finalize("failed", error=exc)
                raise
