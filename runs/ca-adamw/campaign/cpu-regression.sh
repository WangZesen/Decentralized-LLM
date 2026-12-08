#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export PATH="$PWD/.venv-$(uname -m)/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1
files=(tests/test_*.py)
selected=()
for ((idx=SLURM_ARRAY_TASK_ID; idx<${#files[@]}; idx+=4)); do
    selected+=("${files[idx]}")
done
python -m pytest -q -m 'not cuda' "${selected[@]}"
