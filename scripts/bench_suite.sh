#!/usr/bin/env bash
# The benchmark of docs/PLAN.md Phase 5 against one running server: S1-S5, results as JSON in OUT.
#   scripts/bench_suite.sh LABEL URL MODEL [S1 S2 S3 S4 S5 | C32 C64 C128 C256 C512 | SWEEP]
# C<n>: 5 agents at n K tokens of context: CnK-read (5 fresh prompts, 1 token out: the cold start), then CnK (the
#   same prompts, their contexts cached, 2048 tokens out: decode speed). SWEEP = C32 C64 C128 C256 C512.
#   e.g. scripts/bench_suite.sh ours http://127.0.0.1:8002/v1 Qwen4-35B-A3B
# API key, if the server needs one: in ENGINE_API_KEY (never on the command line of this script).
# SEED_BASE separates runs: a server keeps finished conversations, so a rerun needs new seeds to start cold.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL=$1 URL=$2 MODEL=$3; shift 3
SCEN=${*:-S1 S2 S3 S4 S5}
SCEN=${SCEN//SWEEP/C32 C64 C128 C256 C512}
SEED_BASE=${SEED_BASE:-$(date +%s)}
OUT=${OUT:-$ROOT/results/suite/$LABEL-$SEED_BASE}
mkdir -p "$OUT"
PY="$ROOT/.venv/bin/python"

b() {   # b NAME SEED ARGS...: one bench run into OUT/NAME.json
  local name=$1 seed=$2; shift 2
  "$PY" -I "$ROOT/tools/bench.py" --base-url "$URL" --model "$MODEL" --label "$LABEL-$name" --concurrency 5 \
    --timeout 7200 --seed "$seed" ${ENGINE_API_KEY:+--api-key "$ENGINE_API_KEY"} "$@" > "$OUT/$name.json"
  "$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2].ljust(8), {k: d.get(k) for k in
    ('ok','per_stream_tok_s_median','per_stream_tok_s_min','aggregate_tok_s','ttft_s_median','ttft_s_max','wall_s','prompt_tokens_median')})" \
    "$OUT/$name.json" "$name"
}

for s in $SCEN; do case $s in
  S1) b S1-warmup $((SEED_BASE+10)) --prompt-tokens 1000 --max-tokens 256
      b S1 $((SEED_BASE+20)) --prompt-tokens 1000 --max-tokens 1024 ;;
  S2) b S2-warmup $((SEED_BASE+30)) --prompt-tokens 1000 --max-tokens 256 --corpus "$ROOT/src"
      b S2 $((SEED_BASE+40)) --prompt-tokens 1000 --max-tokens 1024 --corpus "$ROOT/src" ;;
  S3) b S3 $((SEED_BASE+50)) --prompt-tokens 550000 --max-tokens 1 ;;
  S4) b S4 $((SEED_BASE+50)) --prompt-tokens 550000 --max-tokens 2048 ;;      # S3's prompts: their contexts are cached
  S5) b S5-read $((SEED_BASE+60)) --prompt-tokens 599000 --max-tokens 1
      b S5 $((SEED_BASE+60)) --prompt-tokens 599000 --max-tokens 2048 ;;      # ~510K tokens: the full 512K window
  C32|C64|C128|C256|C512)   # bench.py's approx tokens are ~0.85 real ones: C512 asks 599000, ~510K, S5's full window
      k=${s#C}; approx=$(( k == 512 ? 599000 : k * 1024 * 100 / 85 )); seed=$((SEED_BASE + 100 + k))
      b "C${k}K-read" $seed --prompt-tokens $approx --max-tokens 1
      b "C${k}K" $seed --prompt-tokens $approx --max-tokens 2048 ;;
  *) echo "unknown scenario $s" >&2; exit 2 ;;
esac; done
echo "results: $OUT"
