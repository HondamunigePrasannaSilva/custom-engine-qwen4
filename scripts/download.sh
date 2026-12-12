#!/usr/bin/env bash
# Download the Qwen4-35B-A3B-FP8 checkpoint (~60 GB) into MODELS_DIR.
# Resumable: re-running continues where it stopped.
#
# HF_HUB_DISABLE_XET=1 is deliberate. The xet transfer path deadlocked on this box
# during an earlier attempt: the snapshot froze at ~7 MB with no progress while
# holding memory. Disabling it uses the plain HTTPS path, which works.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${REPO:-Qwen/Qwen4-35B-A3B-FP8}"
MODELS_DIR="${MODELS_DIR:-/home/prasanna/engines/models}"
DEST="$MODELS_DIR/$(basename "$REPO")"
PY="$ROOT/.tools/venv/bin/python"

[[ -x "$PY" ]] || { echo "run scripts/install.sh first" >&2; exit 1; }
mkdir -p "$DEST"

# Token, if the user has one configured. Never echoed.
if [[ -z "${HF_TOKEN:-}" && -f /home/prasanna/vllm/.env ]]; then
  HF_TOKEN="$(grep -m1 '^HF_TOKEN=' /home/prasanna/vllm/.env | cut -d= -f2- || true)"
fi
export HF_TOKEN
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=0

echo "repo  $REPO"
echo "dest  $DEST"
df -h "$MODELS_DIR" | tail -1

exec "$PY" - "$REPO" "$DEST" <<'PYEOF'
import os, sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
p = snapshot_download(
    repo_id=repo,
    local_dir=dest,
    max_workers=8,
    token=os.environ.get("HF_TOKEN") or None,
)
print("\ncomplete:", p)
total = sum(os.path.getsize(os.path.join(r, f))
            for r, _, fs in os.walk(dest) for f in fs)
print(f"on disk: {total/1e9:.1f} GB")
PYEOF
