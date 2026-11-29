#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/agenttrace-mpl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == "--download" ]]; then
 "$PYTHON" scripts/download.py
 "$PYTHON" scripts/download.py --full
fi
"$PYTHON" src/tasks.py
"$PYTHON" src/prepare.py
"$PYTHON" src/audit.py
"$PYTHON" src/analyze.py
"$PYTHON" src/robustness.py
"$PYTHON" src/figures.py
"$PYTHON" scripts/verify.py
"$PYTHON" src/report.py
