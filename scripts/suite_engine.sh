#!/usr/bin/env bash
# Start one Basalt-family engine on GPU 0 only, run scripts/bench_suite.sh against it, stop it.
#   scripts/suite_engine.sh LABEL ENGINE_ROOT [extra serve flags...]
#   e.g. scripts/suite_engine.sh basalt-8803663 ../third-party/basalt
#        scripts/suite_engine.sh ours .
# PACK, PORT, SCEN (default S1-S5), SEED_BASE and WRAP (a command the server runs under, e.g. nsys launch ...) can be set
# in the environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL=$1 ENG="$(cd "$2" && pwd)"; shift 2
PACK=${PACK:-$ROOT/../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt}
PORT=${PORT:-8002}
LOG="$ROOT/.run/serve-$LABEL.log"
mkdir -p "$ROOT/.run"
(cd "$ENG" && CUDA_VISIBLE_DEVICES=0 exec ${WRAP:-} bin/basalt serve "$PACK" --python "$ROOT/.venv/bin/python" --port "$PORT" \
   --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram "$@") > "$LOG" 2>&1 &
SERVER=$!
trap 'kill -TERM $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 120); do
  curl -sf -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"loaded": true' && break
  kill -0 $SERVER 2>/dev/null || { echo "server exited; see $LOG" >&2; exit 1; }
  sleep 3
done
grep -E "\[server\] (loaded|kv |auto )" "$LOG" || true
"$ROOT/scripts/bench_suite.sh" "$LABEL" "http://127.0.0.1:$PORT/v1" Qwen4-35B-A3B ${SCEN:-}
OUTDIR=$(ls -dt "$ROOT"/results/suite/"$LABEL"-* | head -1)
grep -E "\[server\] (loaded|kv |auto |s[0-9] done)" "$LOG" > "$OUTDIR/server.log" || true
echo "server lines: $OUTDIR/server.log"
