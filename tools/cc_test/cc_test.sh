#!/usr/bin/env bash
# Claude Code end-to-end test against a running engine: N `claude -p` sessions at once, each on its own scratch copy.
#   tools/cc_test/cc_test.sh fix N     # fix 3 bugs in a small package until its 4 tests pass
#   tools/cc_test/cc_test.sh big N     # read ~150K tokens of source (29 files of serve/) in full, then count each file's
#                                      # top-level functions exactly (graded against the real counts)
# Environment: BASE_URL (default http://127.0.0.1:8002), KEY_FILE (required: one key per line, or tools/keys.py's
# "name: key" lines; session i uses line i, cycling - the server's --api-key-file, or one team user each),
# WORK (scratch, default /tmp/cc-test-$USER; must be outside ~/.claude, where Claude Code refuses edits), LABEL.
# Each session runs with an empty environment and its own CLAUDE_CONFIG_DIR, so your own Claude Code settings,
# login, hooks and history are neither used nor touched; tools are limited to file tools (+ the test script for fix).
# Results: results/claude-code/LABEL-MODE-TIME/ (one summary line and a condensed transcript per session).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE=${1:?fix or big}; N=${2:-1}
BASE_URL=${BASE_URL:-http://127.0.0.1:8002}; KEY_FILE=${KEY_FILE:?set KEY_FILE to the server key file}
WORK=${WORK:-/tmp/cc-test-$USER}; LABEL=${LABEL:-ours}
OUT="$ROOT/results/claude-code/$LABEL-$MODE-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$WORK" "$OUT"

# the project template, once: the textkit package, a venv with pytest, and for big the 29 source files and their counts
TPL="$WORK/template-$MODE"
if [ ! -d "$TPL" ]; then
  [ -x "$WORK/venv/bin/python" ] || { uv venv -q --python 3.12 "$WORK/venv" && uv pip install -q --python "$WORK/venv/bin/python" pytest; }
  cp -r "$ROOT/tools/cc_test/textkit_project" "$TPL"
  printf '#!/bin/sh\ncd "$(dirname "$0")" && exec %s -m pytest -q -p no:cacheprovider "$@"\n' "$WORK/venv/bin/python" > "$TPL/run_tests.sh"
  chmod +x "$TPL/run_tests.sh"
  if [ "$MODE" = big ]; then
    mkdir "$TPL/big"; tot=0
    for f in "$ROOT"/serve/*.py "$ROOT"/serve/engine/*.py "$ROOT"/serve/api/*.py; do
      l=$(wc -l < "$f"); c=$(wc -c < "$f")
      { [ "$l" -lt 1900 ] && [ "$l" -gt 60 ]; } || continue
      [ $tot -gt 620000 ] && break
      rel=${f#"$ROOT"/serve/}; cp "$f" "$TPL/big/${rel//\//_}"; tot=$((tot + c))
    done
    python3 - "$TPL/big" > "$WORK/truth-big.json" <<'EOF'
import json, os, re, sys
d = sys.argv[1]
print(json.dumps({f: sum(1 for l in open(os.path.join(d, f)) if re.match(r"(async\s+)?def\s", l)) for f in sorted(os.listdir(d))}))
EOF
  fi
  (cd "$TPL" && git init -q && git add -A && git -c user.name=cc-test -c user.email=cc-test@localhost commit -qm template)
fi

if [ "$MODE" = fix ]; then
  PROMPT="Run ./run_tests.sh to see the failing tests. Fix the bugs in textkit/core.py (do not edit the tests) until every test passes, then run ./run_tests.sh once more to confirm."
  TOOLS=(Read Edit Write Glob Grep "Bash(./run_tests.sh)" "Bash(./run_tests.sh:*)"); TURNS=40; LIMIT=1500
else
  NF=$(ls "$TPL/big" | wc -l)
  PROMPT="The directory big/ holds $NF Python files. Read every one of them in full with the Read tool (read each file completely, in as many parts as needed; do not use Grep, Glob or Bash to skip reading). Then write ANSWER.json: a JSON object mapping each file name (e.g. \"config.py\") to the number of top-level functions in it, i.e. lines that start at column 0 with 'def ' or 'async def ' (methods inside classes do not count). Also give a one-sentence summary of what the code in big/ does at the end of your reply."
  TOOLS=(Read Write Glob); TURNS=120; LIMIT=1800
fi

key_for() {   # key_for I: line I of KEY_FILE (cycling), without a "name: " prefix
  local n; n=$(grep -c . "$KEY_FILE")
  grep . "$KEY_FILE" | sed -n "$(( ($1 - 1) % n + 1 ))p" | sed 's/^[^ ]*: //'
}

session() {   # session I: one Claude Code run on its own copy; prints one summary line
  local i=$1 dir="$WORK/run-$MODE-$1" cfg="$WORK/config-$MODE-$1" t0 t1 rc grade
  rm -rf "$dir" "$cfg"; cp -r "$TPL" "$dir"; mkdir -p "$cfg"
  t0=$(date +%s.%N)
  set +e
  (cd "$dir" && env -i PATH="$PATH" HOME="$HOME" TERM=dumb \
     CLAUDE_CONFIG_DIR="$cfg" CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
     ANTHROPIC_BASE_URL="$BASE_URL" ANTHROPIC_AUTH_TOKEN="$(key_for "$i")" \
     ANTHROPIC_MODEL=qwen4 ANTHROPIC_SMALL_FAST_MODEL=qwen4 CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288 \
     timeout "$LIMIT" claude -p "$PROMPT" --allowedTools "${TOOLS[@]}" --max-turns "$TURNS" \
       --output-format stream-json --verbose < /dev/null > "$dir.jsonl" 2> "$dir.err")
  rc=$?
  set -e
  t1=$(date +%s.%N)
  if [ "$MODE" = fix ]; then
    grade="tests: $("$dir/run_tests.sh" 2>&1 | tail -1); test files changed: $(cd "$dir" && git diff --name-only -- tests | wc -l)"
  else
    grade=$(python3 - "$WORK/truth-big.json" "$dir/ANSWER.json" <<'EOF'
import json, sys
truth = json.load(open(sys.argv[1]))
try:
    ans = json.load(open(sys.argv[2]))
except Exception as e:
    print(f"no valid ANSWER.json ({type(e).__name__})"); sys.exit()
right = sum(1 for f, v in truth.items() if ans.get(f) == v)
print(f"{right}/{len(truth)} files exact, total abs error {sum(abs((ans.get(f) or 0) - v) for f, v in truth.items())}")
EOF
)
  fi
  python3 "$ROOT/tools/cc_test/transcript.py" "$dir.jsonl" > "$OUT/session$i.txt"
  echo "session $i: exit $rc, $(python3 -c "print(round($t1 - $t0, 1))") s, $(python3 "$ROOT/tools/cc_test/transcript.py" --stats "$dir.jsonl"), $grade" \
    | tee "$OUT/session$i.summary"
}

t0=$(date +%s)
for i in $(seq 1 "$N"); do session "$i" & done
wait
echo "mode $MODE, $N sessions at once, wall $(( $(date +%s) - t0 )) s, server ${BASE_URL%%://*}://<host>" | tee "$OUT/run.txt"
cat "$OUT"/session*.summary >> "$OUT/run.txt"
echo "results: $OUT"
