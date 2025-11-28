#!/usr/bin/env bash
# scripts/run_train_tmux.sh
# Start a tmux session that runs the heavy training step (train_oof_and_calib.py).
SESSION="spp_train"
ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )"/.. >/dev/null && pwd )"
LOGDIR="$ROOT/outputs/logs"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "Starting tmux session '$SESSION' - training will log to $LOG"
tmux new -s $SESSION -d "bash -lc 'python3 $ROOT/scripts/train_oof_and_calib.py 2>&1 | tee -a \"$LOG\"'"

echo "tmux session started. Attach with: tmux attach -t $SESSION"
echo "To tail logs: tail -f $LOG"

