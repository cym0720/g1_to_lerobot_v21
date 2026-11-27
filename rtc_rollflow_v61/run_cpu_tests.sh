#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD/open-rail-overlay${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests openpi/packages/openpi-client/src/openpi_client/image_tools_test.py --disable-warnings
