#!/usr/bin/env bash
# The context sweep (5 agents at 32K, 64K, 128K, 256K, 512K: bench_suite.sh SWEEP) for every engine, one after another
# on GPU 0. vLLM runs separately (scripts/suite_vllm.sh). Strata: STRATA_PROFILE (a profile with gpu [0]) and
# STRATA_SCEN (default C32 C64 C128 C256: at 468K it decoded ~1 tok/s, so 512K would take hours).
#   scripts/sweep_all.sh [ours] [basalt-same] [basalt] [strata]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASALT=${BASALT:-$ROOT/../third-party/basalt}
export SCEN=SWEEP
for e in ${*:-ours basalt-same basalt strata}; do case $e in
  ours)        "$ROOT/scripts/suite_engine.sh" ours-e1-c2 "$ROOT" --kv-resident 262144 ;;
  basalt-same) "$ROOT/scripts/suite_engine.sh" basalt-8803663-kvres262k "$BASALT" --kv-resident 262144 ;;
  basalt)      "$ROOT/scripts/suite_engine.sh" basalt-8803663 "$BASALT" ;;
  strata)
    : "${STRATA_PROFILE:?set STRATA_PROFILE}"
    ENGINE_API_KEY=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['api_key'])" "$STRATA_PROFILE")
    export ENGINE_API_KEY
    strata serve --profile "$STRATA_PROFILE" --port 8001 --parallel 5 > "$ROOT/.run/strata-sweep.log" 2>&1 &
    spid=$!
    for _ in $(seq 1 360); do curl -sf -m 2 -H "Authorization: Bearer $ENGINE_API_KEY" http://127.0.0.1:8001/v1/models >/dev/null && break; sleep 5; done
    "$ROOT/scripts/bench_suite.sh" strata http://127.0.0.1:8001/v1 qwen4-35b-a3b-ultra ${STRATA_SCEN:-C32 C64 C128 C256}
    kill -TERM $spid; wait $spid 2>/dev/null ;;
  *) echo "unknown engine $e" >&2; exit 2 ;;
esac; done
