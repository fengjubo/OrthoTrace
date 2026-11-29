#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8767}"
echo "=========================================================="
echo " OrthoTrace Interactive Demo (Zero-Dependency Static Mode)"
echo " Open: http://127.0.0.1:${PORT}/#view=v2"
echo " Press Ctrl-C to stop."
echo "=========================================================="
exec python3 -m http.server "${PORT}" --bind 127.0.0.1 --directory explorer/dist
