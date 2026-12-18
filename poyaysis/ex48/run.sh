#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=${PYTHON:-../../.venv/bin/python}
for program in probe.py test_rules.py maps.py meaning.py; do
    "$python" "$program"
done
