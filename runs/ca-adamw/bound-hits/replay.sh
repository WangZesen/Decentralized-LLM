#!/usr/bin/env bash
set -euo pipefail
project="$SLURM_SUBMIT_DIR"
source "$project/scripts/toolchain.sh"
architecture="$(uname -m)"
activate_toolchain "$project" "$architecture"
export PATH="$project/.venv-$architecture/bin:$PATH"
export PYTHONPATH="$project/runs/ca-bound-hits/source/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cells=(8192-cmp 8192-ring 32000-cmp 32000-ring)
cell="${cells[$SLURM_ARRAY_TASK_ID]}"
exec python "$project/runs/ca-adamw/bound-hits/replay.py" "$project/runs/ca-adamw/results/configs/$cell-ca_adamw.yaml" "$project/runs/ca-bound-hits/trials/$cell"
