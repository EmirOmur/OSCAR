#!/usr/bin/env python
"""Validate the runtime environment against environment_manifest.json.

Ported from notebook cells 3/6/11 (GPU check, deepir env creation, and the
combined version-assertion smoke test). Runs at Docker build time (no GPU
available yet — CPU-only checks) and again at container runtime (full GPU
check, with an explicit CPU fallback rather than a hard failure).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.logging_utils import setup_logger  # noqa: E402
from oscar_pipeline.paths import ProjectPaths  # noqa: E402

logger = setup_logger("validate_environment")

EXPECTED_VERSIONS = {
    "python": "3.7",
    "torch": "1.12.1",
    "mmcv": "1.7.0",
    "mmdet": "2.25.2",
    "mmseg": "0.29.1",
}


def check_python() -> dict:
    version = platform.python_version()
    ok = version.startswith(EXPECTED_VERSIONS["python"])
    return {"name": "python", "found": version, "expected": EXPECTED_VERSIONS["python"], "ok": ok}


def check_package(module_name: str, expected_prefix: str) -> dict:
    try:
        module = __import__(module_name)
        found = getattr(module, "__version__", "unknown")
        ok = str(found).startswith(expected_prefix)
        return {"name": module_name, "found": found, "expected": expected_prefix, "ok": ok}
    except ImportError as exc:
        return {
            "name": module_name,
            "found": None,
            "expected": expected_prefix,
            "ok": False,
            "error": repr(exc),
        }


def check_gpu(require_gpu: bool) -> dict:
    try:
        import torch  # type: ignore

        available = torch.cuda.is_available()
        info = {
            "cuda_available": available,
            "device_name": torch.cuda.get_device_name(0) if available else None,
            "torch_cuda_version": torch.version.cuda,
        }
        if not available:
            message = (
                "No CUDA GPU detected. "
                + ("This is required." if require_gpu else "Falling back to CPU mode.")
            )
            logger.warning(message)
            info["ok"] = not require_gpu
            info["message"] = message
        else:
            info["ok"] = True
            info["message"] = f"GPU detected: {info['device_name']}"
            logger.info(info["message"])
        return info
    except ImportError as exc:
        return {"ok": not require_gpu, "cuda_available": False, "error": repr(exc)}


def check_deepinfrared_repo(paths: ProjectPaths) -> dict:
    repo_dir = paths.repo_dir
    ok = repo_dir.exists() and (repo_dir / "tools" / "train_det.py").exists()
    return {"name": "open-deepinfrared", "path": str(repo_dir), "ok": ok}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-check",
        action="store_true",
        help="Skip GPU checks (used at Docker build time, before any GPU is attached).",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail if no GPU is available (default: warn and continue in CPU mode).",
    )
    parser.add_argument("--out", type=str, default=None, help="Write JSON report to this path.")
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    report = {
        "platform": platform.platform(),
        "python": check_python(),
        "torch": check_package("torch", EXPECTED_VERSIONS["torch"]),
        "mmcv": check_package("mmcv", EXPECTED_VERSIONS["mmcv"]),
        "mmdet": check_package("mmdet", EXPECTED_VERSIONS["mmdet"]),
        "mmseg": check_package("mmseg", EXPECTED_VERSIONS["mmseg"]),
        "deepinfrared_repo": check_deepinfrared_repo(paths),
    }
    if not args.build_check:
        report["gpu"] = check_gpu(require_gpu=args.require_gpu)

    print(json.dumps(report, indent=2, default=str))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    failures = [
        v["name"]
        for k, v in report.items()
        if isinstance(v, dict) and "ok" in v and not v["ok"] and k != "gpu"
    ]
    if not args.build_check and not report.get("gpu", {}).get("ok", True):
        failures.append("gpu")

    if failures:
        logger.error("Environment validation failed for: %s", ", ".join(failures))
        return 1
    logger.info("Environment validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
