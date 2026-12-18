#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results
"${PYTHON:-../../.venv/bin/python}" prompts.py
uv run --no-project --with numpy==2.1.2 --with scipy==1.15.2 python run.py
