SHELL := /bin/bash
COMPOSE := docker compose
COMPOSE_CPU := docker compose -f docker-compose.yml -f docker-compose.cpu.yml
RUN := $(COMPOSE) run --rm oscar
RUN_CPU := $(COMPOSE_CPU) run --rm oscar

FINAL_CONFIG ?= configs/final/oscar_final.yaml
BASELINE_CONFIG ?= configs/experiments/oscar_baseline.yaml
HPO_CONFIG ?= configs/hpo/oscar_hpo.yaml

.PHONY: build build-cpu validate audit prepare-splits train train-cpu resume hpo test analyze upload notebook pipeline clean test-unit lint smoke-test

## Build the GPU image.
build:
	$(COMPOSE) build

## Build the CPU-only image (no NVIDIA Container Toolkit required).
build-cpu:
	$(COMPOSE_CPU) build

## Verify Python/CUDA/PyTorch/MMCV/MMDetection/MMSegmentation versions + GPU.
validate:
	$(RUN) python scripts/validate_environment.py

## Leakage + annotation audit. Must pass before `make train`.
audit:
	$(RUN) python scripts/audit_dataset.py \
		--image-root $${SIRST_ROOT:-/workspace/data/SIRST-V2}/images \
		--annotation-root $${SIRST_ROOT:-/workspace/data/SIRST-V2}/annotations \
		--train $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/hpo/train_hpo.txt \
		--val $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/hpo/val_hpo.txt \
		--test $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/test_full.txt \
		--out outputs/reports/audit

## Generate the leakage-safe HPO train/val split from trainval_full.txt.
prepare-splits:
	$(RUN) python scripts/prepare_splits.py \
		--trainval-full $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/trainval_full.txt \
		--test-full $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/test_full.txt \
		--out-dir $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/hpo

## Train (default: final config). Override with FINAL_CONFIG=configs/... .
train:
	$(RUN) python scripts/train.py --config $(FINAL_CONFIG) --resume auto

## Same as `train` but on the CPU-only compose profile (best-effort, see README).
train-cpu:
	$(RUN_CPU) python scripts/train.py --config $(FINAL_CONFIG) --resume auto

## Explicitly resume a previously interrupted run.
resume:
	$(RUN) python scripts/train.py --config $(FINAL_CONFIG) --resume auto

## Run Optuna HPO.
hpo:
	$(RUN) python scripts/run_hpo.py --config $(HPO_CONFIG)

## One-time protected-test evaluation of the final selected checkpoint.
test:
	$(RUN) python scripts/test.py \
		--config configs/generated/final.py \
		--checkpoint outputs/checkpoints/final/final_selected.pth \
		--test-split $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/test_full.txt \
		--image-dir $${SIRST_ROOT:-/workspace/data/SIRST-V2}/images \
		--annotation-dir $${SIRST_ROOT:-/workspace/data/SIRST-V2}/annotations

## Post-hoc analysis report (confusion matrix, PR/F1, calibration, HTML report).
analyze:
	$(RUN) python scripts/posthoc_analysis.py \
		--predictions outputs/experiments/final_test_once/predictions.pkl \
		--test-split $${SIRST_ROOT:-/workspace/data/SIRST-V2}/splits/test_full.txt \
		--image-dir $${SIRST_ROOT:-/workspace/data/SIRST-V2}/images \
		--annotation-dir $${SIRST_ROOT:-/workspace/data/SIRST-V2}/annotations \
		--run-name final

## Upload every persistent artifact/metric to MLflow (DagsHub or local fallback).
upload:
	$(RUN) python scripts/upload_mlflow.py

## Launch JupyterLab on http://localhost:8888 for notebooks/OSCAR_SIRSTV2_LOCAL.ipynb .
notebook:
	$(COMPOSE) run --rm --service-ports oscar \
		python -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser --notebook-dir=/workspace --allow-root

## Full pipeline: validate -> audit -> baseline -> hpo -> final -> test -> analyze -> upload.
pipeline: validate audit
	$(RUN) python scripts/train.py --config $(BASELINE_CONFIG) --resume auto
	$(MAKE) hpo
	$(RUN) python scripts/train.py --config $(FINAL_CONFIG) --resume auto
	$(RUN) python scripts/select_best_checkpoint.py --run-dir outputs/experiments/final --run-name final --strategy best_metric
	$(MAKE) test
	$(MAKE) analyze
	$(MAKE) upload

## Run the pure-Python unit test suite (no GPU/dataset required).
test-unit:
	$(RUN) python -m pytest tests/ -v

## CPU-only, dataset-free correctness check against a synthetic dataset —
## exercises the real entrypoints end-to-end (audit -> split -> train.py).
## See README.md section 19.
smoke-test:
	$(RUN_CPU) bash tests/fixtures/run_cpu_smoke_test.sh

## Lint with ruff.
lint:
	$(RUN) ruff check src scripts tests

## Remove generated outputs (checkpoints/experiments/logs/reports/predictions/visualizations/runs).
## Never touches data/ or committed source.
clean:
	rm -rf outputs/checkpoints/* outputs/experiments/* outputs/logs/* \
		outputs/reports/* outputs/predictions/* outputs/visualizations/* \
		outputs/runs/* configs/generated
