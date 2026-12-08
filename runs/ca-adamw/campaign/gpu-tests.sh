#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export PATH="$PWD/.venv-$(uname -m)/bin:$PATH"
exec python -m pytest -q tests/test_ca_adamw.py tests/test_packed_cuda.py -x
