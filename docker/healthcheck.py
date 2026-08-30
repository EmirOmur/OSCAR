#!/usr/bin/env python
"""Docker HEALTHCHECK: the training stack imports cleanly.

Deliberately does NOT require a GPU (the container is healthy whether or
not `docker run --gpus all` was used) — GPU availability is reported by
`scripts/validate_environment.py`, which is a separate, explicit check.
"""

import sys

try:
    import mmcv  # noqa: F401
    import mmdet  # noqa: F401
    import torch  # noqa: F401

    import oscar_pipeline  # noqa: F401
except Exception as exc:  # noqa: BLE001
    print(f"UNHEALTHY: {exc!r}", file=sys.stderr)
    sys.exit(1)

print("OK")
sys.exit(0)
