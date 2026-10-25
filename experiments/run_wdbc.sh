#!/usr/bin/env bash
# Semi-synthetic WDBC experiment: real breast-cancer cytology covariates, simulated
# treatment and outcomes (seeds 1-50 per outcome surface), then its tables and macros.
#
#   bash experiments/run_wdbc.sh            # main runs + preprocessing note (A11) + tables
#   bash experiments/run_wdbc.sh --tuning   # also re-run the warm-start selection (seeds 101-130)
#   bash experiments/run_wdbc.sh --fast     # 1 seed, 20 epochs (smoke test)
#
# JOBS (parallel workers, default 10) and THREADS (per worker, default 2)
# can be set in the environment; PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
args=()
configs=(configs/experiments/wdbc_quadratic.yaml configs/experiments/wdbc_sigmoid.yaml
         configs/experiments/ablations/A11_wdbc_preprocessing.yaml)
for a in "$@"; do
    if [[ $a == --tuning ]]; then configs+=(configs/experiments/tuning/wdbc_warmstart.yaml)
    else args+=("$a"); fi
done
$PY scripts/run_simulation.py "${configs[@]}" \
    --jobs "${JOBS:-10}" --threads "${THREADS:-2}" ${args[@]+"${args[@]}"}
if [[ " $* " != *" --fast "* ]]; then
    $PY scripts/make_wdbc_tables.py
fi
