#!/usr/bin/env bash
# vLLM (Docker image vllm/vllm-openai:qwen4) on GPU 0 only, through scripts/bench_suite.sh, then stopped.
#   scripts/suite_vllm.sh LABEL [extra vLLM flags...]
#   e.g. scripts/suite_vllm.sh vllm
#        scripts/suite_vllm.sh vllm-mtp --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
# MODEL_DIR (default ../models/Qwen4-35B-A3B-NVFP4), PORT (8004), SCEN, SEED_BASE as in bench_suite.sh.
# The flags are those of the box's own vLLM service (/home/prasanna/vllm/docker-compose.yml) with one card instead
# of two: --tensor-parallel-size 1, --max-num-seqs 5, --max-model-len 524288. The n-gram (PLE) table goes to pinned
# host RAM by vLLM's default (EngramConfig.cpu_offload).
# The image declares CUDA 13.2; this box's driver is 13.1. NVIDIA_DISABLE_REQUIRE=1 skips that check (CUDA minor-version
# compatibility within 13.x), as the box's own vLLM service runs the same image on this driver.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL=$1; shift
MODEL_DIR="$(cd "${MODEL_DIR:-$ROOT/../models/Qwen4-35B-A3B-NVFP4}" && pwd)"
PORT=${PORT:-8004}
NAME="bench-$LABEL"
LOG="$ROOT/.run/serve-$LABEL.log"
mkdir -p "$ROOT/.run"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=0 -e NVIDIA_DISABLE_REQUIRE=1 --ipc host --network host --ulimit memlock=-1 \
  -e HF_HUB_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -v "$MODEL_DIR":/model:ro \
  vllm/vllm-openai:qwen4 --model /model --served-model-name qwen4 --trust-remote-code \
  --tensor-parallel-size 1 --max-model-len 524288 --max-num-seqs 5 --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --disable-flashinfer-autotune \
  --enable-prefix-caching --reasoning-parser qwen4 --host 127.0.0.1 --port "$PORT" "$@" > /dev/null
trap 'docker logs "$NAME" > "$LOG" 2>&1 || true; docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
for _ in $(seq 1 720); do
  curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ] || { docker logs "$NAME" 2>&1 | tail -30; exit 1; }
  sleep 5
done
docker logs "$NAME" 2>&1 | grep -iE "KV cache|maximum concurrency|model weights took|GPU KV" | tail -5 || true
"$ROOT/scripts/bench_suite.sh" "$LABEL" "http://127.0.0.1:$PORT/v1" qwen4 ${SCEN:-}
OUTDIR=$(ls -dt "$ROOT"/results/suite/"$LABEL"-* | head -1)
docker logs "$NAME" 2>&1 | grep -iE "KV cache|maximum concurrency|model weights|throughput|preempt" > "$OUTDIR/server.log" || true
echo "server lines: $OUTDIR/server.log"
