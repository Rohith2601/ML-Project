#!/usr/bin/env bash
# scripts/run_pipeline.sh
# Sequentially run the standard pipeline with logging.
set -euo pipefail
ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )"/.. >/dev/null && pwd )"
LOGDIR="$ROOT/outputs/logs"
mkdir -p "$LOGDIR"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOGDIR/pipeline_$TS.log"

echo "Starting pipeline at $(date)  (log -> $LOG)"
{
  echo "=== START PIPELINE $TS ==="
  echo "1) prepare features"
  python3 "$ROOT/scripts/1_prepare_features.py" 2>&1 | tee -a "$LOG"
  echo "2) map and pca images"
  python3 "$ROOT/scripts/map_and_pca_images.py" 2>&1 | tee -a "$LOG"
  echo "3) build feature matrix"
  python3 "$ROOT/scripts/build_feature_matrix.py" 2>&1 | tee -a "$LOG"
  echo "4) train oof and calibrate"
  python3 "$ROOT/scripts/train_oof_and_calib.py" 2>&1 | tee -a "$LOG"
  echo "5) evaluate sample preds"
  python3 "$ROOT/scripts/evaluate_sample_preds.py" 2>&1 | tee -a "$LOG"
  echo "=== PIPELINE FINISHED ==="
} 2>&1 | tee -a "$LOG"

echo "Pipeline completed at $(date). Check $LOG for details."

