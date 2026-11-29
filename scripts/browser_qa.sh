#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="/tmp/explorer_qa"
mkdir -p "$OUT"
rm -f "$OUT"/*.png "$OUT"/*.html "$OUT"/*.log

PORT=8767
PY="../final/.venv/bin/python"
MODE="local_api"

if [ -x "$ROOT/$PY" ]; then
  echo "Starting full local evidence server via $PY ..."
  "$ROOT/$PY" "$ROOT/explorer/serve.py" --port "$PORT" >"$OUT/server.log" 2>&1 &
  SRV_PID=$!
else
  MODE="static"
  echo "Starting static HTTP server via python3 ..."
  python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$ROOT/explorer/dist" >"$OUT/server.log" 2>&1 &
  SRV_PID=$!
fi

cleanup() {
  kill "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/data/overview.json" >/dev/null 2>&1; then
    break
  fi
  sleep 0.3
done

if [ "$MODE" = "local_api" ]; then
  echo "Running local API integration checks..."
  "$ROOT/$PY" "$ROOT/scripts/check_explorer_api.py"
fi

EDGE="/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
PROF="$OUT/edge_prof"
mkdir -p "$PROF"

capture() {
  local name="$1"
  local url="$2"
  local size="$3"
  "$EDGE" --headless=new --disable-gpu --user-data-dir="$PROF" \
    --virtual-time-budget=6000 --window-size="$size" \
    --screenshot="$OUT/$name.png" "$url" >/dev/null 2>"$OUT/$name.log"
}

echo "Capturing real Microsoft Edge screenshots across all 4 views + mobile..."
capture "01_map" "http://127.0.0.1:$PORT/#view=map" "1440,1280"
capture "02_patterns" "http://127.0.0.1:$PORT/#view=patterns&status=replicated&pattern=27adc39a11b2" "1440,1280"
capture "03_compare" "http://127.0.0.1:$PORT/#view=compare&match=harness&task=browsecompplus:1020&fixed=openai_solo&left=4fad8197a4ef_4580211e&right=f08e7795ae73_8466ec86&pattern=e8a559d0f6b3" "1440,1280"
capture "04_evidence" "http://127.0.0.1:$PORT/#view=evidence&session=85f3f982da8d_f29ceb6e&step=4" "1440,1280"
capture "05_mobile" "http://127.0.0.1:$PORT/#view=map" "412,915"

# Also dump rendered DOM for the evidence view to confirm local API / data loaded cleanly
"$EDGE" --headless=new --disable-gpu --user-data-dir="$PROF" \
  --virtual-time-budget=6000 --dump-dom \
  "http://127.0.0.1:$PORT/#view=evidence&session=85f3f982da8d_f29ceb6e&step=4" \
  >"$OUT/evidence_dom.html" 2>/dev/null

ls -lh "$OUT"/*.png
echo "DOM check:"
grep -oE "LOCAL PARQUET API|STATIC SNAPSHOT MODE|Assertion failed|ModuleNotFoundError|10,038 of 10,038" "$OUT/evidence_dom.html" | sort -u || true
