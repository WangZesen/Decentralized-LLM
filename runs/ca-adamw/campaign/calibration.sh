#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1
exec ".venv-$(uname -m)/bin/python" scripts/report_ca_adamw.py runs/ca-adamw/campaign --calibration-only
