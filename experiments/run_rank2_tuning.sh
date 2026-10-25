#!/usr/bin/env bash
# Rank-2 hyperparameter search and its references: the tuning stages (seeds 101-110),
# the tuned and untuned configurations and the oracle-start diagnostic (seeds 1-20).
# Summary: outputs/tables/tuning_rank2.md (written by make_paper_tables.py).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
$PY scripts/run_simulation.py configs/experiments/tuning/*.yaml \
    configs/experiments/nonlinear_rank2.yaml \
    --jobs "${JOBS:-10}" --threads "${THREADS:-2}"
$PY scripts/make_paper_tables.py
