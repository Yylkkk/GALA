#!/usr/bin/env bash
# Reviewer note: optional tmux launcher for the parameter sweeps.
# 2 tmux windows: alpha+mu | lam1+lam2 (aligned with main.py protocol)
#
# Usage:
#   bash run_param_sensitivity_parallel.sh
# After all finish:
#   python -u exp_param_sensitivity.py --merge

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="protoac_param_sens"
GPU="${1:-0}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists."
  echo "  attach: tmux attach -t $SESSION"
  exit 1
fi

# Archive old results
STAMP=$(date +%Y%m%d_%H%M%S)
ARCHIVE="$SCRIPT_DIR/param_sensitivity_archive_$STAMP"
mkdir -p "$ARCHIVE"
for f in param_sensitivity_*.json logs_param_sens_*.txt; do
  [ -f "$SCRIPT_DIR/$f" ] && mv "$SCRIPT_DIR/$f" "$ARCHIVE/"
done
echo "Archived old results to $ARCHIVE"

export PYTHONUNBUFFERED=1

tmux new-session -d -s "$SESSION" -n "alpha_mu" -c "$SCRIPT_DIR" \
  "python -u exp_param_sensitivity.py --param alpha --gpu $GPU 2>&1 | tee logs_param_sens_alpha.txt && \
   python -u exp_param_sensitivity.py --param mu --gpu $GPU 2>&1 | tee logs_param_sens_mu.txt; \
   echo 'DONE alpha+mu'; exec bash"

tmux new-window -t "$SESSION" -n "lam1_lam2" -c "$SCRIPT_DIR" \
  "python -u exp_param_sensitivity.py --param lam1 --gpu $GPU 2>&1 | tee logs_param_sens_lam1.txt && \
   python -u exp_param_sensitivity.py --param lam2 --gpu $GPU 2>&1 | tee logs_param_sens_lam2.txt; \
   echo 'DONE lam1+lam2'; exec bash"

echo "Started session: $SESSION (GPU $GPU)"
echo "  attach: tmux attach -t $SESSION"
echo "  merge:  cd $SCRIPT_DIR && python -u exp_param_sensitivity.py --merge"
