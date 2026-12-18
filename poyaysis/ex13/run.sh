#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p results
py=${PYTHON:-../../.venv/bin/python}
"$py" control.py
"$py" train.py
"$py" inspect_heads.py
"$py" regions.py
"$py" diagnose.py
"$py" replicate.py
"$py" restriction.py
"$py" extra.py
uv run --no-project --with numpy==2.1.2 --with matplotlib==3.11.2 python report.py
"$py" verify.py
