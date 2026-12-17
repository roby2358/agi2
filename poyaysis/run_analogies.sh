#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONHASHSEED=0
run_python() {
    uv run --no-project --python 3.12 --with numpy==2.1.2 --with scipy==1.18.1 --with matplotlib==3.11.2 python "$@"
}
for ex in ex09 ex10 ex11 ex12; do
    run_python "$ex/experiment.py"
    if [ "$ex" = ex10 ]; then run_python ex10/composition.py; fi
done
run_python verify_analogies.py
