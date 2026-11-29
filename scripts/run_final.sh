#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/agenttrace-mpl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PYTHON" src/final_core.py
"$PYTHON" src/final_lineage_audit.py
"$PYTHON" src/final_mining.py
"$PYTHON" src/final_semisynthetic.py
"$PYTHON" src/final_knowledge.py
"$PYTHON" explorer/serve.py --index-only
"$PYTHON" src/final_figures.py
"$PYTHON" src/final_export.py
node --check explorer/dist/app.js
node explorer/check-ui.cjs
"$PYTHON" scripts/verify_final.py
"$PYTHON" src/final_report.py
"$PYTHON" src/final_manifest.py
