# Migration Report — Colab Notebook → Local/Docker Pipeline

Source notebook: `legacy/OSCAR_SIRSTV2_COLAB_ORIGINAL.ipynb` (110 cells,
unmodified). This report maps every notebook cell group to where its logic
now lives, what was stripped, what was added, and what could and could not
be verified without a GPU/dataset/live DagsHub token in this environment.

## 1. Which cells moved where

| Notebook cells | What they did | New location |
|---|---|---|
| 1-3 | Drive mount, path constants, GPU check | `src/oscar_pipeline/paths.py` (env-var driven, no Drive), `scripts/validate_environment.py` |
| 5-19 | micromamba env creation, pinned pip installs, Open-DeepInfrared clone+install, version/model-build smoke tests | `Dockerfile` (build-time, no micromamba — the whole image *is* the isolated env), `scripts/validate_environment.py` (runtime check) |
| 21-25 | Show Drive tree, write `environment_manifest.json` | `ProjectPaths.as_dict()`, `scripts/validate_environment.py --out` |
| 27-30 | Install MLflow, read `DAGSHUB_TOKEN` from **Colab Secrets**, write a `chmod 600` bash env file, connection test | `src/oscar_pipeline/mlflow_utils.py` (`MLflowSession`, reads `.env`/environment variables — see section 2) |
| 32-36 | First-draft HPO runner skeleton (`oscar_hpo_runner.py`, `--cfg-options`-based, unseeded), Optuna+MLflow smoke test | **Not ported** — this was an earlier iteration superseded by cell 71's runner (see below); the smoke test isn't needed once `run_hpo.py` has real unit/integration coverage |
| 38 | Path constants for the integrated pipeline | `src/oscar_pipeline/paths.py` |
| 40-42 | Clone SIRST-V2, validate dataset/splits exist, 80/20 leakage-safe HPO train/val split | `scripts/prepare_splits.py` (ported near-verbatim: same `train_test_split(seed=42, test_size=0.20)`, same overlap asserts) |
| 44-48 | Write+run a leakage-audit script (byte/pixel/perceptual-hash hashing, filename-sequence heuristic across train/val/test), report + near-duplicate preview | `scripts/audit_dataset.py` (hashing/leakage logic ported near-verbatim) — **extended** with XML/bbox validation the original never had (see section 3) |
| 50-58 | SIRST-V2/NoCo/architecture visualizations | **Not ported as standalone scripts** — these were one-off diagram generators for the paper, not part of the reproducible train/eval loop; the notebook's `notebooks/OSCAR_SIRSTV2_LOCAL.ipynb` is still the place to regenerate ad-hoc visuals like this if needed |
| 60 | Extract hyperparameters from the official config | `src/oscar_pipeline/config_builder.py::OFFICIAL_RECIPE` |
| 62 | **Authoritative** path/constant cell for the rest of the pipeline (canonical checkpoint names, Optuna DB, fixed hyperparameters) | `src/oscar_pipeline/paths.py`, `src/oscar_pipeline/checkpointing.py::CANONICAL_NAMES`, `configs/hpo/oscar_hpo.yaml` |
| 63 | `checkpoint_utils.py` (validate/select/promote checkpoints) | `src/oscar_pipeline/checkpointing.py` (ported near-verbatim: `epoch_number`, `validate_checkpoint`, `select_checkpoint`, `promote`) — **extended** with the richer metadata schema spec section 8 requires (git commit, Docker image tag, dependency versions, dataset split hash, selection strategy) |
| 64 | `build_robust_oscar_config.py` (leaf-field mmdet config overrides) | `src/oscar_pipeline/config_builder.py::build_config` (ported near-verbatim) |
| 65 | `verify_training_gate.py` (hard assertions on the official recipe) | `src/oscar_pipeline/config_builder.py::verify_official_recipe` (ported near-verbatim) |
| 67-69 | mmcv config-dump fix, baseline config gen+validate, validate-or-train baseline checkpoint | `scripts/train.py` (the validate-or-train pattern is now `--resume auto`), `configs/experiments/oscar_baseline.yaml` |
| 71 | **`oscar_hpo_resume_safe.py`** — the real/authoritative Optuna HPO runner (seeded TPE, per-trial config dump, train-then-separately-evaluate, resume-by-counting-COMPLETE-trials, `catch=` fault tolerance) | `scripts/run_hpo.py` (ported near-verbatim; the earlier cell-35 skeleton was intentionally NOT ported — see cells 32-36 row above) |
| 77-79 | Start/resume HPO with live logs; **recover `best_trial.json` by re-scanning trial dirs** (a workaround that always wrote `best_params: {}`); validate+promote best checkpoint | `scripts/run_hpo.py` writes a *correct* `best_trial.json` (with real `best_params`) directly from Optuna's own trial records — **the cell-78 recovery workaround is not needed** in the port because nothing here can lose that state the way a crashed Colab runtime could | 
| 81-83 | Recover HPO params via regex from `trial_config.py` (needed because of the cell-78 gap above), build final config, validate-or-train final model, one-time protected-test eval | `scripts/train.py::apply_best_trial_params` (direct JSON read — no regex recovery needed), `configs/final/oscar_final.yaml` (`from_best_trial: true`), `scripts/test.py` |
| 85-87 | Final audit, DagsHub check, upload **all** persistent artifacts (metadata, configs, visualizations, leakage reports, logs, checkpoints, HPO trial dirs) to MLflow experiment `"OSCAR HPO"` | `scripts/upload_mlflow.py` |
| 88-96 | Predictions+XML → tables; confusion matrix/PR/F1/threshold sweep; calibration+residuals; geometry distributions; qualitative examples; HTML report; upload post-hoc artifacts to a **different** experiment (`"OSCAR Posthoc Analysis"`) under **unnamespaced** metric keys (`precision`, not `test/precision`) | `scripts/posthoc_analysis.py` (consolidated single script; ~20 individual notebook figures reduced to the essential set per category — see section 4) |
| 97-101 | Colab-restart environment repair cells (reinstall MLflow deps, fix `pkg_resources`/`setuptools`) | **Not ported** — these existed only because Colab VMs reset; a Docker image doesn't reset |
| 102 | Regex-parse mmdet text logs into per-run CSVs (despite the cell title, it calls **no** MLflow function) | `src/oscar_pipeline/logging_utils.py::parse_training_log/parse_validation_log` (ported regex, generalized to any log path instead of three hardcoded run-type branches) |
| 103-104 | Local-only curve comparison plots, reload DagsHub creds | `scripts/select_best_checkpoint.py` produces the equivalent curve+marker plot per run |
| 105 | **The actual source of `train/*` and `validation/*` MLflow metric names** — `MlflowClient.log_batch` time-series backfill into experiment `"OSCAR Curves"`, 500-point batches with retry/backoff | `src/oscar_pipeline/mlflow_utils.py::log_metrics_batch` + `src/oscar_pipeline/metrics.py::TRAIN_METRIC_MAP/VALIDATION_METRIC_MAP` (exact key mapping ported verbatim) |
| 106-107 | Environment/log-file checks before the final upload | Folded into `scripts/upload_mlflow.py`'s existence checks |
| 108 | Final test metrics → MLflow (`test/*` names, retry/backoff, log-selection-by-content-score heuristic), experiment `"OSCAR Curves"` | `scripts/test.py` (writes `test_metrics.json`) + `scripts/upload_mlflow.py` (`TEST_METRIC_MAP`, ported verbatim) |
| 109 | Best HPO params → `"OSCAR Curves"`, **without** the `best_` prefix cell 87 used (an inconsistency between the two cells for the same values) | `scripts/upload_mlflow.py` (consolidated — see section 5) |

## 2. Colab dependencies removed

- `google.colab.drive.mount(...)` — deleted; nothing in this project ever
  mounts anything, all paths are environment variables (section 5 of
  README.md / `src/oscar_pipeline/paths.py`).
- `from google.colab import userdata` (Colab Secrets, used to read
  `DAGSHUB_TOKEN`) — replaced with plain environment variables loaded from
  `.env` (see `.env.example`); `MLflowSession` reads
  `MLFLOW_TRACKING_URI`/`_USERNAME`/`_PASSWORD` the same way the notebook's
  subprocess environment did, just without the Colab-only credential
  source.
- `%%bash` / `%%writefile` magic cells, `#@title` form cells — none of
  these exist outside Jupyter; every one became a plain `.py` file under
  `scripts/` or `src/oscar_pipeline/`.
- `micromamba` / `/content/micromamba` — removed entirely. The notebook
  needed a second, isolated Python 3.7 environment *inside* Colab's own
  Python; a Docker image *is* that isolation, so there is exactly one
  Python environment inside the container (see `Dockerfile`).
- Hardcoded `/content/drive/MyDrive/OSCAR_HPO/...` paths (dozens of
  occurrences across the notebook) — replaced by `ProjectPaths`
  (`PROJECT_ROOT`, `DATA_ROOT`, `SIRST_ROOT`, `OUTPUT_ROOT`,
  `CHECKPOINT_DIR`, `EXPERIMENT_DIR`, `LOG_DIR`, `REPORT_DIR`, spec
  section 5), defaulting to `/workspace/...` inside the container.
- `subprocess.run(["micromamba", "run", "-n", "deepir", ...])` wrapping —
  removed; scripts call `sys.executable` directly since there's only one
  Python in the image.
- Colab-restart repair cells (97-101) — removed; not applicable to a
  container that doesn't reset between runs.

## 3. New functionality not in the original notebook

The spec asked for several things the notebook never implemented. These
are new code, called out explicitly so it's clear what "ported" does and
doesn't cover:

- **Early stopping** (`src/oscar_pipeline/early_stopping.py`,
  `src/oscar_pipeline/mmdet_hooks.py::EarlyStoppingHook`) — the notebook
  always trained a fixed epoch count (12 for baseline/final, 8 for HPO
  trials). See README section 12.
- **Elbow/knee-point checkpoint selection**
  (`src/oscar_pipeline/elbow_selection.py`) — did not exist at all.
- **Annotation/bbox validation in the dataset audit**
  (`scripts/audit_dataset.py::validate_xml`) — the original
  `sirstv2_leakage_audit.py` only hashed and compared **image files**; it
  never opened, parsed, or validated a single `.xml` annotation or bbox.
  Missing/corrupt-XML and invalid/zero-area-bbox detection is new.
- **Checkpoint metadata schema extensions**
  (`src/oscar_pipeline/checkpointing.py::CheckpointMetadata`) — git commit,
  Docker image tag, dependency versions, dataset split hash, selection
  strategy. The original `checkpoint_utils.py` metadata was much thinner
  (path, size, keys, state_dict item count, epoch).
- **NaN/Inf tensor check inside `validate_checkpoint`** and **NaN/Inf
  training-loss safe-stop** (`EarlyStoppingHook.after_train_iter`) — new.
- **Optuna resume/fault-tolerance additions**: PostgreSQL storage support
  (in addition to SQLite), stale-`RUNNING`-trial recovery on startup,
  per-trial failure-reason capture, automatic-FAIL on NaN `mNoCoAP`,
  `MedianPruner`/`HyperbandPruner` support with an epoch-by-epoch
  resume loop for real mid-trial pruning — none of this existed in either
  HPO-runner generation in the notebook (no pruner was ever configured).
- **`scripts/validate.py --compute-loss`** — a genuine `return_loss=True`
  validation-loss forward pass, explicitly separate from the mNoCoAP
  inference metric. The notebook never computed a validation loss at all.
- **Local MLflow fallback** (`MLflowSession`) — the notebook's three upload
  cells (87/96/108) all raised `RuntimeError` immediately if
  `MLFLOW_TRACKING_USERNAME`/`PASSWORD` weren't set, with no offline path.
  This project falls back to a local `file://` tracking store instead.
- **Unified MLflow metric/tag scheme** — see section 5.

## 4. Where the port is intentionally smaller than the notebook

- `scripts/posthoc_analysis.py` consolidates notebook cells 89-95 (7 cells,
  ~30 individual named figures) into one script covering every analysis
  *category* (confusion matrix, PR/F1 threshold sweep, calibration,
  bounding-box residuals, geometry distributions, qualitative
  best/worst/false-positive examples, HTML report) but not every redundant
  chart variant (e.g. the notebook plots precision-vs-threshold and
  recall-vs-threshold as two separate figures in addition to the combined
  F1 plot; this port keeps the F1 plot and the PR curve, which carry the
  same information). False-negative qualitative examples (present in the
  notebook) were also dropped from the consolidated script for time;
  best/worst/false-positive are implemented. The dataset/architecture
  diagram generators (cells 50-58) were not ported as CLI scripts — they
  were one-off paper-figure generators, not part of the train/eval loop.
- Optuna trial checkpoints in this port are pruned to whatever
  `max_keep_ckpts` you configure (default 2, matching the notebook);
  nothing changed there.

## 5. MLflow scheme: consolidated, not three inconsistent experiments

The notebook logged to **three different MLflow experiments** with
inconsistent naming for the same underlying values:

- `"OSCAR HPO"` (cell 87): Optuna bookkeeping only (trial counts,
  `best_mNoCoAP`, `best_<param>` params) + a bulk artifact dump. No
  `train/*`/`validation/*`/`test/*` metrics at all, despite the cell's name
  suggesting a complete upload.
- `"OSCAR Curves"` (cells 105/108/109): the actual `train/*`/`validation/*`
  time series (cell 105) and `test/*` metrics (cell 108), plus best-HPO
  params **without** the `best_` prefix cell 87 used for the same values
  (cell 109).
- `"OSCAR Posthoc Analysis"` (cell 96): `precision`/`recall`/`f1` with
  **no namespace prefix**, while cell 108 logs the same values as
  `test/precision`/`test/recall`/`test/f1` in a different experiment.

This project logs everything into **one configurable experiment**
(`MLFLOW_EXPERIMENT_NAME`, default `"OSCAR HPO"`), differentiated by a
`run_type` tag (`train`, `hpo_trial`, `hpo_parent`, `final_test`,
`artifact_upload`) instead of by experiment name, and every script imports
the same `TRAIN_METRIC_MAP`/`VALIDATION_METRIC_MAP`/`TEST_METRIC_MAP` from
`src/oscar_pipeline/metrics.py` — so `test/precision` means the same thing
everywhere it appears, logged exactly once per run.

## 6. What was verified vs. what could not be

This migration was done without a GPU, without the SIRST-V2 dataset, and
without a live DagsHub token available in this environment. Verified:

**Static / syntax checks (this environment, no daemon or GPU needed):**
- `python -m py_compile` on every file in `src/`, `scripts/`, `tests/`,
  `docker/` — all pass.
- Both notebooks (`legacy/` original and `notebooks/OSCAR_SIRSTV2_LOCAL.ipynb`)
  parse as valid `nbformat` JSON.
- All four YAML configs under `configs/` parse and are dicts.
- `.env.example` has no malformed `KEY=VALUE` lines.
- `docker build --check .` — Dockerfile lints clean, no warnings.
- `docker compose config` on both `docker-compose.yml` (GPU profile) and
  `docker-compose.yml -f docker-compose.cpu.yml` (CPU override) — both
  produce valid merged configs.
- `make -n` dry-run on every Makefile target — all expand correctly, tabs
  verified.
- Every `src/oscar_pipeline` module that doesn't require `torch`/`mmcv`
  imports cleanly on a plain Python 3 interpreter
  (`paths`, `logging_utils`, `metrics`, `early_stopping`,
  `elbow_selection`, `checkpointing`, `mlflow_utils`, `predictions`).
  `config_builder` and `mmdet_hooks` correctly defer their `mmcv` import
  (module-level for `mmdet_hooks`, since it must register at import time;
  lazy/function-level for `config_builder`) and fail only on the calls
  that actually need mmcv, exactly as intended for a machine without the
  full stack installed.
- `ruff check src scripts tests` — {RUFF_RESULT}
- `pytest tests/ -v` — **32/32 passed** (paths, metrics/IoU math,
  early-stopping state machine including resume round-trip, elbow
  detection, checkpoint epoch-parsing/selection). This is real execution
  of real logic, not a mock — everything these tests cover has no
  dependency on torch/mmcv/mmdet/a GPU/the dataset.

**Runtime / GPU / dataset checks — NOT performed, cannot be claimed as verified:**
- `docker compose build` (the actual multi-gigabyte image build: CUDA base
  pull, Python 3.7 via deadsnakes, pinned PyTorch/MMCV/MMDetection install,
  Open-DeepInfrared clone+editable-install): {DOCKER_BUILD_RESULT}
- Any real training/HPO/test run against the SIRST-V2 dataset — no dataset
  was available in this environment.
- GPU detection/CUDA runtime behavior (`scripts/validate_environment.py`'s
  GPU branch, `EarlyStoppingHook` inside an actual mmcv `EpochBasedRunner`)
  — no GPU was available; the CPU fallback path is implemented and the
  script runs its CPU branch without error, but was not exercised against
  real training.
- DagsHub/MLflow remote connectivity — no token was available; the local
  `file://` fallback path in `MLflowSession` was not itself executed
  end-to-end against a live run (though its code path is straightforward
  and unit-testable in isolation — it wasn't in this pass).
- `EarlyStoppingHook`/`OptunaPruningHook`-equivalent behavior inside a real
  mmcv `Hook` lifecycle — the hook class imports and its pure-Python
  decision logic (`EarlyStopping`) is fully unit tested, but the mmcv
  integration itself (`runner._max_epochs` truncation trick,
  `runner.log_buffer.output` reads) could not be exercised without mmcv +
  a real training loop.

## 7. Final checkpoint selection

Default: `checkpoint_selection: best_metric` in every provided config —
the global maximum of `validation/mNoCoAP` across the run. Early stopping
(when enabled) decides *when training stops*; `best_metric` (not
necessarily the last epoch) decides *which checkpoint you get*. Elbow
selection is available (`--strategy elbow` on
`scripts/select_best_checkpoint.py`) but is explicitly documented as an
auxiliary diagnostic, not the default, because SIRST-V2 fine-tuning curves
are short and noisy enough that a knee point can be a noise artifact — see
README section 12.

## 8. Files intentionally not copied into this repository

- `oscar_final_hpo_clean.pth` (the shared final checkpoint) — not copied
  into the repo; large binary checkpoints are a Docker-volume/output
  artifact, never committed (see `.gitignore`). Use
  `scripts/migrate_notebook_outputs.py --source <old Drive export>` to pull
  it (and `environment_manifest.json`/`best_trial.json`) into the new
  `outputs/checkpoints/legacy/final_selected.pth` layout.
- `environment_manifest.json` and `best_trial.json` from the original run
  are preserved under `legacy/` for reference/provenance, alongside the
  original training log (`legacy/sample_training_log_20260803.log`).
