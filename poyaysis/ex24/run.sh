#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=${PYTHON:-../../.venv/bin/python}
if ! "$python" -c 'import scipy' 2>/dev/null; then
    deps=$(uv run --no-project --python "$python" --with scipy==1.15.2 --with numpy==2.1.2 python -c 'import scipy,pathlib;print(pathlib.Path(scipy.__file__).parents[1])')
    export PYTHONPATH="$deps:${PYTHONPATH:-}"
fi
"$python" experiment.py
"$python" slices.py
"$python" stress.py
"$python" language_trial.py
"$python" passage_search.py
"$python" compile_routes.py
"$python" bags.py
"$python" replay.py
