# License notes

This repository (the Docker/pipeline/scripts/tests/config code under
`Dockerfile`, `docker-compose*.yml`, `scripts/`, `src/`, `tests/`,
`configs/`, `Makefile`) is provided as-is for research and educational use.
No license file was supplied with the original notebook, so no blanket
open-source license is asserted here — add one (MIT/Apache-2.0/etc.)
explicitly if you intend to redistribute this code.

This project depends on and orchestrates several third-party components,
each under its own license/terms — check each before redistributing model
weights or derived artifacts:

- **Open-DeepInfrared** (`https://github.com/YimianDai/open-deepinfrared`,
  pinned commit `3398042a1273005492a343596b064ebd4fe511b4`) — see that
  repository's own license.
- **Open-SIRST-V2 dataset** (`https://github.com/YimianDai/open-sirst-v2`)
  — see that repository's own license/terms for the dataset itself.
- **MMDetection / MMCV / MMSegmentation** (OpenMMLab, Apache-2.0).
- **PyTorch / Torchvision** (BSD-style license).
- **Optuna** (MIT), **MLflow** (Apache-2.0).

If you fork this project for your own paper/release, replace this file
with an explicit `LICENSE` matching your intended terms.
