#!/usr/bin/env bash
# CPU smoke test: exercises the REAL entrypoints (audit -> split -> config
# build+gate -> scripts/train.py -> tools/train_det.py) end-to-end against a
# tiny synthetic dataset, entirely under /tmp so it never touches a real
# mounted data/ or outputs/ volume. No GPU required (does not assert CUDA is
# available); it is not a substitute for a real GPU training run against the
# actual SIRST-V2 dataset — see README.md "Smoke test" for what this does
# and does not prove.
set -euo pipefail

SMOKE_ROOT=/tmp/oscar_smoke_test
rm -rf "$SMOKE_ROOT"
mkdir -p "$SMOKE_ROOT"

export PROJECT_ROOT="$SMOKE_ROOT"
export DATA_ROOT="$SMOKE_ROOT/data"
export SIRST_ROOT="$SMOKE_ROOT/data/SIRST-V2-synthetic"
export OUTPUT_ROOT="$SMOKE_ROOT/outputs"
export CHECKPOINT_DIR="$OUTPUT_ROOT/checkpoints"
export EXPERIMENT_DIR="$OUTPUT_ROOT/experiments"
export LOG_DIR="$OUTPUT_ROOT/logs"
export REPORT_DIR="$OUTPUT_ROOT/reports"
export RUNS_DIR="$OUTPUT_ROOT/runs"
export CONFIGS_DIR="$SMOKE_ROOT/configs"

echo "=== [1/5] Generating synthetic dataset (8 tiny images, not real SIRST-V2) ==="
python tests/fixtures/generate_synthetic_dataset.py --out "$SIRST_ROOT" --train 4 --val 2 --test 2

echo "=== [2/5] scripts/prepare_splits.py ==="
python scripts/prepare_splits.py \
  --trainval-full "$SIRST_ROOT/splits/trainval_full.txt" \
  --test-full "$SIRST_ROOT/splits/test_full.txt" \
  --out-dir "$SIRST_ROOT/splits/hpo" \
  --val-fraction 0.5

echo "=== [3/5] scripts/audit_dataset.py (must pass before training is allowed) ==="
mkdir -p "$REPORT_DIR/audit"
python scripts/audit_dataset.py \
  --image-root "$SIRST_ROOT/images" \
  --annotation-root "$SIRST_ROOT/annotations" \
  --train "$SIRST_ROOT/splits/hpo/train_hpo.txt" \
  --val "$SIRST_ROOT/splits/hpo/val_hpo.txt" \
  --test "$SIRST_ROOT/splits/test_full.txt" \
  --out "$REPORT_DIR/audit"
python -c "
import json
report = json.load(open('$REPORT_DIR/audit/dataset_audit.json'))
assert report['passed'], report
print('dataset audit passed:', report)
"

echo "=== [4/5] Writing a 1-epoch smoke-test training config ==="
mkdir -p "$CONFIGS_DIR"
cat > "$CONFIGS_DIR/smoke_test.yaml" <<YAML
run_name: smoke_test
mode: smoke_test
base_config: ${OPEN_DEEPINFRARED_DIR:-/opt/open-deepinfrared}/configs/oscar/sota/oscar_w_noco_head_r18_caffe_fpn_p2_128_gn-head_1x_sirst_det2noco.py
dataset:
  root: $SIRST_ROOT
  train_split: $SIRST_ROOT/splits/hpo/train_hpo.txt
  val_split: $SIRST_ROOT/splits/hpo/val_hpo.txt
  test_split: $SIRST_ROOT/splits/test_full.txt
training:
  lr: 0.001
  weight_decay: 0.01
  warmup_iters: 1
  epochs: 1
  batch_size: 1
  workers: 0
  seed: 42
  load_from: null
checkpoint_selection: best_metric
YAML

echo "=== [5/5] scripts/train.py --config smoke_test.yaml (1 epoch, CPU) ==="
python scripts/train.py --config "$CONFIGS_DIR/smoke_test.yaml" --resume none --no-mlflow

echo "=== Verifying run-tracking outputs were produced ==="
test -f "$REPORT_DIR/audit/dataset_audit.json"
LATEST_RUN_DIR=$(ls -td "$RUNS_DIR"/*/ | head -1)
test -f "${LATEST_RUN_DIR}summary.json"
python -c "
import json
summary = json.load(open('${LATEST_RUN_DIR}summary.json'))
assert summary['status'] == 'completed', summary
print('run-tracker summary status:', summary['status'])
print('run_id:', summary['run_id'])
"
test -f "${LATEST_RUN_DIR}metrics.csv"
test -f "${LATEST_RUN_DIR}environment.json"
test -f "${LATEST_RUN_DIR}git_info.json"

echo "SMOKE TEST PASSED"
