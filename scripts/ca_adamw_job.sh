#!/usr/bin/env bash
set -euo pipefail
# Slurm copies the batch script to its spool. Read the pinned source path from the campaign.
source_tree="$(cat "$1/source-path.txt")"
project="$(cd "$1/../../.." && pwd)"
architecture="$(uname -m)"
source "$project/scripts/toolchain.sh"
activate_toolchain "$project" "$architecture"
export PYTHONPATH="$source_tree/src:$source_tree/scripts"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PATH="$project/.venv-$architecture/bin:$PATH"
exec python "$source_tree/scripts/ca_adamw_study.py" worker "$1" "$2"
