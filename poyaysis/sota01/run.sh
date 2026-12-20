#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python=${PYTHON:-../../.venv/bin/python}
if [ ! -x "$python" ]; then python=${PYTHON:-python3}; fi
exec "$python" repl.py
