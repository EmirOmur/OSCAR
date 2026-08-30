# OSCAR / SIRST-V2 — Local, Docker-based Training Pipeline

## 1. Project purpose

Reproducible, local/Docker port of a Colab notebook that trains **OSCAR**
(Open-DeepInfrared) on **SIRST-V2** for small infrared-target detection:
leakage-safe dataset audit, Optuna HPO, mNoCoAP evaluation, post-hoc
analysis, and MLflow/DagsHub experiment logging — with no Colab
dependency, no hardcoded paths, and every training run captured in a
self-contained, reproducible run folder (see section 14).

The original notebook is preserved unchanged in [`legacy/`](legacy/). See
[`migration_report.md`](migration_report.md) for what moved where. The
notebook under [`notebooks/`](notebooks/) is for inspection/small
experiments only — training, HPO, testing and MLflow upload run as CLI
scripts under [`scripts/`](scripts/), inside Docker.

## 2. Repository structure

```
oscar-sirstv2/
├── Dockerfile, docker-compose.yml, docker-compose.cpu.yml
├── Makefile                    # thin wrappers around `docker compose run ...`
├── requirements.txt, pyproject.toml
├── .env.example                 # copy to .env — the only file you edit for local config
├── .github/workflows/ci.yml     # CPU-only lint/test/build CI (no GPU on GitHub runners)
├── configs/
│   ├── base/oscar_base.yaml          # shared defaults/reference
│   ├── experiments/oscar_baseline.yaml
│   ├── hpo/oscar_hpo.yaml
│   └── final/oscar_final.yaml
├── scripts/                     # the actual entrypoints — see section 11-13
│   ├── train.py                  # <-- MAIN entrypoint (train / resume / fine-tune)
│   ├── validate_environment.py, audit_dataset.py, prepare_splits.py
│   ├── run_hpo.py, validate.py, test.py, select_best_checkpoint.py
│   ├── posthoc_analysis.py, upload_mlflow.py, migrate_notebook_outputs.py
├── src/oscar_pipeline/           # importable package all scripts share
│   ├── paths.py                   # env-var-driven path resolution (no hardcoded paths)
│   ├── experiment_tracking.py     # per-run tracking folder — see section 14
│   ├── config_builder.py, checkpointing.py, early_stopping.py, elbow_selection.py
│   ├── metrics.py, predictions.py, logging_utils.py, mlflow_utils.py, mmdet_hooks.py
├── tests/                       # pure-Python unit tests (no GPU/mmdet needed)
│   └── fixtures/                  # synthetic dataset generator + CPU smoke test script
├── notebooks/OSCAR_SIRSTV2_LOCAL.ipynb
├── legacy/                      # original Colab notebook + its provenance files, untouched
├── data/                        # bind-mounted; put the real dataset here (empty in git)
└── outputs/                     # bind-mounted; all runtime results land here (empty in git)
```

**Entrypoint**: `scripts/train.py`, invoked as `python scripts/train.py --config <path.yaml>`
(or `make train`). It does not depend on the current working directory —
every path it touches comes either from an explicit `--config`/`--resume`
argument or from `oscar_pipeline.paths.ProjectPaths`, which resolves
everything from environment variables (`PROJECT_ROOT`, `DATA_ROOT`,
`SIRST_ROOT`, `OUTPUT_ROOT`, ... — see `.env.example`), never a hardcoded
absolute path.

## 3. System requirements

- Docker Engine 24+ with the Compose plugin (`docker compose version`).
- For GPU training: an NVIDIA GPU, a recent driver, and the **NVIDIA
  Container Toolkit** (section 8). CPU-only machines can build the image
  and run everything except real training at a useful speed (section 16).
- ~15 GB disk for the image (CUDA 11.3 devel base + Python 3.7 compiled
  from source + PyTorch + MMDetection stack), plus space for the SIRST-V2
  dataset and checkpoints.
- `git`.
- A DagsHub account + access token if you want remote MLflow logging
  (optional — see section 14; training never fails without it).

## 4. Cloning from GitHub

```bash
git clone <this-repository-url> oscar-sirstv2
cd oscar-sirstv2
```

Nothing else needs to be fetched to *build* the image — the SIRST-V2 repo
and Open-DeepInfrared (pinned commit) are cloned automatically inside the
Dockerfile / at dataset-prep time (sections 6-8).

## 5. Preparing `.env`

```bash
cp .env.example .env
```

Every variable in `.env.example` has a working default for the standard
Docker layout; the two you should actually look at:

- `UID` / `GID` — run `id -u` / `id -g` on the host so the container's
  non-root user matches your host user (avoids root-owned files under
  `data/`/`outputs/`):
  ```bash
  sed -i "s/^UID=.*/UID=$(id -u)/; s/^GID=.*/GID=$(id -g)/" .env
  ```
- `DAGSHUB_TOKEN`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`,
  `MLFLOW_TRACKING_URI` — optional, only needed for remote MLflow logging
  (section 14).

`.env` is git-ignored; `.env.example` contains no real secrets (verify
with `git log -p -- .env` after cloning if you want to double check — it
should show no history, since `.env` has never been committed).

## 6. Preparing the dataset

Place [Open-SIRST-V2](https://github.com/YimianDai/open-sirst-v2) under
`./data/SIRST-V2` (bind-mounted to `/workspace/data/SIRST-V2` — see
[`data/README.md`](data/README.md)):

```bash
git clone https://github.com/YimianDai/open-sirst-v2.git data/SIRST-V2
```

Expected layout:

```
data/SIRST-V2/
├── images/
├── annotations/          # Pascal-VOC XML, one per image
└── splits/
    ├── trainval_full.txt
    └── test_full.txt
```

Then, inside the container:

```bash
make prepare-splits   # derives splits/hpo/{train_hpo,val_hpo}.txt from trainval_full.txt
make audit             # REQUIRED before training — see section 10
```

If the dataset is missing or malformed, `scripts/audit_dataset.py` and
`scripts/prepare_splits.py` fail with a specific, actionable error (missing
file path, missing split file, etc.) rather than a generic crash — see
section 17.

## 7. Preparing model weights

Two things load pretrained weights, both handled automatically — nothing
to download by hand:

- The OSCAR backbone's ImageNet-pretrained init
  (`open-mmlab://resnet18_v1c`) is fetched by MMDetection itself the first
  time a *baseline* (`mode: official`, `load_from: null`) run starts; it
  caches under `~/.cache/torch` inside the container (not persisted across
  containers unless you also mount a cache volume — add one to
  `docker-compose.yml` if you want to avoid re-downloading it every run).
- Every other run (`mode: hpo`, `mode: smoke_test`, or the final run)
  loads a **project-produced** checkpoint via `training.load_from` /
  `training.from_best_trial: true` in its YAML config — these are the
  canonical checkpoints under `outputs/checkpoints/<run_name>/` produced
  by an earlier run (baseline → HPO → final), never something you fetch
  externally.

If you already have a checkpoint from the original notebook's Google Drive
export (e.g. `oscar_final_hpo_clean.pth`), import it with:

```bash
docker compose run --rm oscar python scripts/migrate_notebook_outputs.py \
  --source /path/to/old/OSCAR_HPO --run-name legacy
```

## 8. Docker image build

```bash
docker compose build oscar    # or: make build
```

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
for the GPU profile:

```bash
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify the toolkit works before building this project's image:

```bash
docker run --rm --gpus all nvidia/cuda:11.3.1-base-ubuntu20.04 nvidia-smi
```

Notes on the build itself:

- Python 3.7 is **compiled from source** (python.org's own tarball), not
  installed from Ubuntu's `deadsnakes` PPA — Ubuntu 20.04 ships Python 3.8
  by default and has no 3.7 package, and the PPA route depends on reaching
  `launchpad.net`, which is blocked on some networks. Building from
  python.org has no third-party-infrastructure dependency.
- The build runs `scripts/validate_environment.py --build-check` as its
  last step — Python/PyTorch/MMCV/MMDetection/MMSegmentation import and
  version checks. The build **fails** if any pinned version is wrong.
- No dataset, checkpoint, or `outputs/` content is ever baked into the
  image (see `.dockerignore`) — only code (`src/`, `scripts/`, `configs/`)
  and the pinned dependency stack.

## 9. GPU verification

```bash
docker compose run --rm oscar python -c \
  "import torch; print(torch.__version__); print(torch.cuda.is_available()); \
   print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

or the fuller check (section 10):

```bash
make validate
```

## 10. Environment validation

```bash
make validate
```

Runs `scripts/validate_environment.py`: Python/PyTorch/MMCV/MMDetection/
MMSegmentation versions against `legacy/environment_manifest.json`'s pins,
the Open-DeepInfrared repo/commit, and GPU availability. If no GPU is
found it **warns and continues** (does not fail) unless you pass
`--require-gpu` — see section 16 for what that means for training.

## 11. Starting training

**Required first**: `make audit` must have produced a passing
`outputs/reports/audit/dataset_audit.json` — `scripts/train.py` refuses to
start otherwise (spec: training must not start before a passing audit).

```bash
make train                                             # configs/final/oscar_final.yaml
make train FINAL_CONFIG=configs/experiments/oscar_baseline.yaml
```

or directly:

```bash
docker compose run --rm oscar \
  python scripts/train.py --config configs/final/oscar_final.yaml
```

Every epoch validates (no `--no-validate`); the only validation signal is
`validation/mNoCoAP`, computed by mmdet's own `EvalHook`. Nothing here
fabricates a validation or test loss — see `migration_report.md` section
"validation vs. protected test" for the exact accounting of what's real.

## 12. Running validation / test

```bash
# standalone validation-set re-check (any checkpoint, any split)
docker compose run --rm oscar python scripts/validate.py \
  --config outputs/experiments/final/final.py \
  --checkpoint outputs/checkpoints/final/best_mnocoap.pth

# the ONE-TIME protected-test evaluation, after a final checkpoint is selected
make test
```

`scripts/test.py` only ever runs against `test_full` — mNoCoAP,
NoCoAP10-90, precision/recall/F1 (the last three from an auxiliary
IoU-matching analysis). It is meant to run exactly once per final model.

## 13. Resuming from a checkpoint

```bash
docker compose run --rm oscar python scripts/train.py \
  --config configs/final/oscar_final.yaml --resume auto
docker compose run --rm oscar python scripts/train.py \
  --config configs/final/oscar_final.yaml --resume outputs/experiments/final/latest.pth
docker compose run --rm oscar python scripts/train.py \
  --config configs/final/oscar_final.yaml --resume none
```

`--resume auto` (the default) looks for `latest.pth` in the run's mmdet
work directory and resumes if present. Early-stopping state
(`early_stopping_metadata.json`) is reloaded on resume too, so
patience/best-value tracking survives a restart. Optuna HPO
(`scripts/run_hpo.py`) is separately resumable by re-running the same
command — it counts existing `COMPLETE` trials in its (persistent, SQLite
or PostgreSQL) storage and only runs the shortfall.

## 14. Where logs and results live

Two complementary layers, both under the bind-mounted `outputs/` (host
`./outputs`, container `/workspace/outputs` — **survives the container
exiting or being removed**, since it's a real host directory, not an
anonymous Docker volume):

### `outputs/runs/<run_id>/` — one self-contained folder per training run

Written by `src/oscar_pipeline/experiment_tracking.py`, created at the
start of every `scripts/train.py` invocation:

```
outputs/runs/<run_id>/
├── config.yaml               # resolved pipeline config actually used
├── environment.json          # python/torch/cuda/cudnn/mmcv/mmdet versions, docker image tag
├── system_info.json          # CPU model, RAM, GPU name(s)/VRAM, device, AMP availability
├── git_info.json             # this repo's commit SHA, branch, dirty flag, remote URL
├── command.txt                # exact argv the run was launched with
├── metrics.csv                # one row per epoch: train_* (mean per epoch) + validation_* columns
├── metrics.jsonl              # same data, one JSON object per line
├── summary.json               # status (running/completed/failed), start/end time, duration,
│                                 best_metric, full traceback if it failed
├── checkpoints/
│   └── canonical_checkpoint_paths.json   # points at outputs/checkpoints/<run_name>/ (not copied — see below)
├── plots/, logs/run.log (full tee'd stdout), predictions/
```

`run_id` = `<UTC timestamp>_<experiment_name>_<8-hex-suffix>` — always
unique, never overwritten. **Checkpoints are referenced, not duplicated**
into the run folder (`.pth` files can be hundreds of MB and already live
at a stable path everything else reads from) — see below.

A run that fails partway (bad config, subprocess crash, Ctrl-C) still gets
a `summary.json` with `status: "failed"` and the full traceback;
whatever metrics/checkpoints were produced before the failure are left
exactly as they were — nothing is deleted on failure.

### `outputs/checkpoints/`, `outputs/experiments/`, `outputs/reports/`, ... — canonical/stable paths

The paths every script actually reads from (checkpoints, mmdet work dirs,
audit reports, post-hoc analysis) — see the table in the previous version
of this section, still accurate:

| Folder | Contents |
|---|---|
| `outputs/checkpoints/<run_name>/` | `last.pth`, `best_mnocoap.pth`, `early_stop.pth`, `elbow_selected.pth`, `final_selected.pth` + one `.json` metadata file each |
| `outputs/experiments/<run_name>/` | mmdet work_dir: per-epoch checkpoints, training logs, generated config copy |
| `outputs/experiments/hpo_trials/` | one folder per Optuna trial + `best_trial.json` |
| `outputs/reports/` | audit reports, checkpoint-selection reports, post-hoc CSVs/JSON |
| `outputs/visualizations/` | plots, qualitative examples, the post-hoc `index.html` report |

If MLflow/DagsHub is not configured, all of the above is still fully
populated — MLflow is an *additional* remote mirror, not the source of
truth (see section 18).

## 15. Creating a new experiment config

Copy an existing one and edit the fields you need — see
`configs/final/oscar_final.yaml` for the fullest example (dataset splits,
`training.{lr,weight_decay,warmup_iters,epochs,batch_size,workers,seed,
load_from}`, `early_stopping.{patience,min_delta,min_epochs,max_epochs}`,
`checkpoint_selection`):

```bash
cp configs/experiments/oscar_baseline.yaml configs/experiments/my_experiment.yaml
# edit configs/experiments/my_experiment.yaml
docker compose run --rm oscar python scripts/train.py --config configs/experiments/my_experiment.yaml
```

`mode: official` enforces the exact published hyperparameters (hard gate,
`src/oscar_pipeline/config_builder.py::verify_official_recipe`); `mode:
hpo` requires `training.load_from` (fine-tuning) and allows searched
hyperparameters; `mode: smoke_test` (section 19) relaxes the exact-value
checks but still enforces the architecture/loss/optimizer invariants —
LR/batch/epoch count are intentionally **not** freely overridable in
`official` mode, because the whole point of that gate is to guarantee a
baseline run reproduces the published recipe, not just "a" recipe.

## 16. CPU vs. GPU

```bash
make build-cpu
docker compose -f docker-compose.yml -f docker-compose.cpu.yml run --rm oscar \
  python scripts/validate_environment.py
```

`scripts/validate_environment.py` and `scripts/train.py` both detect the
absence of a GPU and fall back automatically — a warning, not a crash.
**What CPU mode is verified for**: environment validation, dataset audit,
split preparation, config generation/gating, unit tests, and the CPU
smoke test (section 19) all run and pass with no GPU. **What CPU mode is
NOT verified for**: real training to convergence on the actual SIRST-V2
dataset with the pinned mmdet 2.25.2/mmcv-full 1.7.0/PyTorch 1.12.1 stack.
This combination was only validated against a GPU (Tesla T4, see
`legacy/environment_manifest.json`); CPU training is architecturally
possible (no custom CUDA ops in OSCAR's head/neck/backbone) and the smoke
test does run one real CPU training epoch end-to-end on synthetic data,
but is expected to be extremely slow on the real dataset — see
`migration_report.md` for exactly what was and wasn't re-verified in this
migration.

## 17. Common errors and fixes

**`docker: Error response from daemon: could not select device driver`**
NVIDIA Container Toolkit isn't installed/configured (section 8), or use
`docker-compose.cpu.yml`.

**Build fails at `validate_environment.py --build-check`**
A pinned version mismatch — check the printed JSON report for which
package; re-check `legacy/environment_manifest.json` for the original
target.

**`scripts/train.py` exits immediately with "dataset audit did not pass"**
Run `make audit` first, or pass `--skip-audit-check` if you've deliberately
decided to proceed with known dataset issues (not recommended).

**`docker compose` fails with "env file .env not found"**
Run `cp .env.example .env` first (section 5) — compose reads `.env`
automatically and errors out if it's missing.

**HPO seems to restart from trial 0 after a crash**
It shouldn't — `run_hpo.py` counts existing `COMPLETE` trials in the
Optuna storage and only runs the shortfall. If the SQLite file was on a
non-persistent path (not under `outputs/`), it's gone; `outputs/` must be
a real bind mount, not an anonymous volume (it is, by default — check you
didn't override `HOST_OUTPUT_DIR` in `.env` to something ephemeral).

**MLflow upload hangs or errors out**
Check `.env`'s `MLFLOW_TRACKING_URI`/`_USERNAME`/`_PASSWORD`. Training and
HPO still work either way — only MLflow logging falls back to a local
`file://outputs/experiments/mlruns` store; nothing blocks on the network.

**Permission denied writing to `outputs/` or `data/`**
`UID`/`GID` in `.env` don't match your host user (section 5). Rebuild
after fixing them.

**A run's `outputs/runs/<run_id>/summary.json` never appears / results
seem to vanish when the container exits**
This was a real bug in an earlier version of `docker-compose.yml` (a
`working_dir` override that pointed the container's default relative paths
at a directory *not* under the `outputs/` bind mount). Fixed — if you see
this again, check `docker-compose.yml` has no `working_dir:` override.

## 18. Reproducibility notes

- One seed, everywhere: `training.seed` (config, default 42 everywhere) —
  Python `random`, NumPy, PyTorch (CPU+CUDA), and `--deterministic` passed
  to `tools/train_det.py` (matches the original notebook's `Set random
  seed to 42, deterministic: True`).
- `--deterministic` sets `torch.backends.cudnn.deterministic = True` and
  disables `cudnn.benchmark` — exact reproducibility at some speed cost;
  this is always on, matching the original pipeline.
- Every training run's `outputs/runs/<run_id>/` folder (section 14)
  records the resolved config, full environment/system/git state, and
  per-epoch metrics — enough to answer "what exactly produced this run"
  without re-reading terminal scrollback.
- Every checkpoint's `.json` metadata additionally records: epoch, global
  step, validation mNoCoAP, NoCoAP10-90, train loss, learning rate,
  hyperparameters, git commit, Docker image tag, dependency versions,
  dataset split hash (from `outputs/reports/audit/split_hashes.json`),
  random seed, and selection strategy.
- Dependency versions are pinned throughout (`requirements.txt`,
  Dockerfile) and Open-DeepInfrared is cloned at a fixed commit, never
  `master`.
- MLflow is optional and additive — reproducibility does not depend on a
  network connection or a DagsHub account (section 14).

## 19. Smoke test

A CPU-only, GPU-free, dataset-free correctness check that exercises the
**real** entrypoints — not a separate demo script — against a tiny
synthetic dataset (`tests/fixtures/generate_synthetic_dataset.py`: 8 tiny
generated PNGs with one bright square each, standing in for a small IR
target; not real infrared imagery, no license concerns):

```bash
docker compose run --rm oscar bash tests/fixtures/run_cpu_smoke_test.sh
```

It runs, in order, against the synthetic dataset, entirely under `/tmp`
(never touches your real mounted `data/`/`outputs/`):
`generate_synthetic_dataset.py` → `scripts/prepare_splits.py` →
`scripts/audit_dataset.py` (asserts `passed: true`) → generates a 1-epoch
`mode: smoke_test` config → `scripts/train.py` (one real epoch, actually
calling `tools/train_det.py`) → asserts `outputs/runs/<run_id>/summary.json`
has `status: "completed"` and that `metrics.csv`/`environment.json`/
`git_info.json` exist. See section 16 and `migration_report.md` for what
this does and does not prove about real-dataset GPU training.

This is also run in CI (`.github/workflows/ci.yml`, `docker-build` job) on
every push to `main`.

## 20. Cleaning up

```bash
make clean            # removes outputs/{checkpoints,experiments,logs,reports,predictions,visualizations,runs}/*
                       # and configs/generated/ — never touches data/ or source code
docker compose down    # stop/remove the container (data/outputs on host are untouched)
docker image rm oscar-sirstv2:local   # remove the built image entirely
```
