#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/agenttrace-mpl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PYTHON" src/phase2_extract.py
"$PYTHON" src/phase2_audit.py
"$PYTHON" src/phase2_experiment.py
"$PYTHON" src/phase2_direction_control.py
"$PYTHON" src/phase2_cases.py
"$PYTHON" src/phase2_figures.py
"$PYTHON" scripts/verify_phase2.py
"$PYTHON" src/phase2_report.py
