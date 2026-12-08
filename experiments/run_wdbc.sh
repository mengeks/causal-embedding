#!/usr/bin/env bash
# Semi-synthetic WDBC experiment: real breast-cancer cytology covariates, simulated
# treatment and outcomes (seeds 1-50), the preprocessing note A11 (seeds 1-20), then
# the WDBC tables and macros.
#
#   bash experiments/run_wdbc.sh            # full run
#   bash experiments/run_wdbc.sh --fast     # 1 seed, 20 epochs (smoke test)
#
# JOBS (parallel workers, default 10) and THREADS (per worker, default 2)
# can be set in the environment; PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
$PY scripts/run_simulation.py \
    configs/experiments/wdbc_quadratic.yaml configs/experiments/ablations/A11_wdbc_preprocessing.yaml \
    --jobs "${JOBS:-10}" --threads "${THREADS:-2}" "$@"
if [[ " $* " != *" --fast "* ]]; then
    $PY scripts/make_wdbc_tables.py
fi
