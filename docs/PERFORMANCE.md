# Performance: target, roofline, and the measured baseline

## Target

**5 concurrent agents, 512K context each, 100-150 tok/s per agent.**
That is **500-750 tok/s aggregate**.

## Is it physically possible? Yes, on one RTX 5090.

Qwen4-35B-A3B activates ~3B parameters per token. At 4-bit that is ~1.50 GB of
weight traffic per token. An RTX 5090 has 1792 GB/s of memory bandwidth.

| | tok/s |
|---|---|
| single-stream roofline, 1 GPU | **1,195** |
| batch-5 ceiling, perfect expert overlap (8 distinct) | 5,973 |
| batch-5 ceiling, moderate overlap (20 distinct) | 2,811 |
| batch-5 ceiling, **worst case** (40 distinct, zero sharing) | **1,493** |
| **target** | **500-750** |

Even assuming the five streams share no experts at all, the ceiling is ~2x the
requirement. **Memory bandwidth is not the constraint.**

## Measured baseline (Strata 0.2.29, engine 0.1.77, same box)

Hardware: 2x RTX 5090 (only one used), Threadripper 7960X, 123 GB RAM, PCIe 4.0 x16.
Model: Qwen4-35B-A3B Ultra, q4_lite weights, Q8_0 PLE, int8 KV, MTP drafting on.

| scenario | per-stream | aggregate | TTFT |
|---|---|---|---|
| 1 agent, 1K ctx | 196.4 tok/s | 196.4 | 0.21 s |
| 5 agents, 1K ctx | 49.1 tok/s | **207.9** | 0.90 s |
| 1 agent, 200K ctx | 175.6 tok/s | - | 59.2 s prefill (~3,380 tok/s) |
| 1 agent, 510K ctx | 136.6 tok/s | - | 196.2 s prefill (~2,600 tok/s) |

**Single stream reaches only 16.4% of roofline, and aggregate barely moves from 1 to 5
streams (196 -> 208).** A batched decode that amortised weight reads across slots would
scale far better than that. This flat curve is the headroom the engine is after.

## Where the baseline appears to lose its throughput

Observed on this box, from the engine's own logs:

1. **Aggregate does not scale with batch.** 196 -> 208 tok/s going 1 -> 5 streams means
   weight reads are not being amortised across slots. This is the single biggest lever:
   a proper batched MoE GEMV should approach the ceilings above.
2. **PLE table is read from SSD on the token path.** `--ple-io direct` is the default:
   "unbuffered SSD reads, the table never enters RAM or the file cache". 160M rows,
   90 B each. With 5 slots that is 5x the random-read load per step.
   *Do not "fix" this by locking it in RAM:* tested here, the 20.3 GB table plus 23.3 GB
   of pinned experts drives a 123 GB box into swap and throughput falls **5.7x**
   (196 -> 34 tok/s). A custom engine should instead keep hot n-gram rows in VRAM and
   batch the cold fetches.
3. **Expert residency spills.** 83.6% of experts in VRAM, the rest in pinned host RAM.
   Measured impact is small here (94.8% of *routed* experts were on-card, 0 drive reads),
   so this is a second-order concern.
4. **No chunked-prefill continuous batching.** Admission is one request at a time, so a
   long prefill stalls other slots. vLLM-style chunked prefill is the fix.

## Acceptance test

`tools/bench.py` is the gate. It speaks the OpenAI API, streams, and reports per-stream
and aggregate tok/s plus TTFT. The build is done when:

```
python3 tools/bench.py --base-url http://127.0.0.1:8001/v1 --model qwen4 \
  --concurrency 5 --prompt-tokens 1024 --max-tokens 256
# per_stream_tok_s_median >= 100, ok == 5
```

and the same at `--prompt-tokens 500000` with 5 slots still resident.
