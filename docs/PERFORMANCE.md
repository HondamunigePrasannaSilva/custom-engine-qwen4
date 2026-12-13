# Performance: target, roofline, and the measured baseline

## Target

**5 concurrent agents, 512K context each, 100-150 tok/s per agent.**
That is **500-750 tok/s aggregate**.

## Measured on this box (Phase 1 probe)

Measured by `qwen4-bench`, a Phase 1 probe since removed with the `native/` skeleton when the
engine moved to the Basalt extract (it is in git history at `dec11c9`). On an idle RTX 5090:

```
gpu              NVIDIA GeForce RTX 5090 (sm_120, 33.7 GB)
spec bandwidth   1792 GB/s (512-bit @ 14001 MHz)
read bandwidth   1700 GB/s     <- 94.8% of spec
ple-style gather 998.6 M rows/s (4096 scattered 90 B rows)   <- see caveat below
```

Two results matter:

- **The roofline denominator is real.** A plain streaming read reaches 94.8% of the
  spec sheet, so the numbers below are measured, not nominal.
- **A VRAM-resident PLE table makes the n-gram lookup nearly free** — ~1.0 G scattered
  90 B rows/s. *Caveat:* real rows are 128 B (FP8) / 136 B (Q8_0), and the probe reuses
  one 4096-row index set, which sits in L2 after the first launch - so this figure is
  L2/launch-bound and overstates a DRAM gather. The conclusion likely survives (a step
  needs only hundreds of rows) but needs a re-measurement. Strata reads that table from SSD only because 20.3 GB does not fit beside
  26 GB of weights on one 32 GB card. **It does fit in a second card's VRAM.** That is
  the strongest argument for the two-GPU layout: not compute, but making PLE resident.

## Is it physically possible? Yes, on one RTX 5090.

Qwen4-35B-A3B activates ~3B parameters per token. At 4-bit that is ~1.50 GB of
weight traffic per token, against the **1700 GB/s measured above**.

All figures below use the **measured** 1700 GB/s, not the 1792 GB/s spec sheet.

| | tok/s |
|---|---|
| single-stream roofline, 1 GPU | **1,133** |
| Strata today, single stream | 196 - **17.3% of roofline** |
| Strata today, 5 streams aggregate | 208 |
| batch-5 ceiling, perfect expert overlap (8 distinct) | 5,667 |
| batch-5 ceiling, moderate overlap (20 distinct) | 2,667 |
| batch-5 ceiling, **worst case** (40 distinct, zero sharing) | **1,417** |
| **target** | **500-750** |

Even assuming the five streams share no experts at all, the ceiling is ~2x the
requirement. **Memory bandwidth is not the constraint - provided the assumptions
below hold.**

### Assumptions this table rests on (review, 2026-12-12)

Estimates, not measurements; they bound the decision Phase 1c has to make.

- **It assumes 4-bit weights everywhere.** The checkpoint is FP8 for the MoE experts
  only; attention, linear attention, hyper-connections, shared expert, embeddings and
  `lm_head` are BF16. Run as shipped, the active set is roughly 4 GB/token, not 1.5 -
  single-stream roofline ~425 tok/s, and the batch-5 worst case falls to the target's
  edge. **The engine must requantise (experts and the big BF16 matrices) for the
  headroom above to exist.** That is a Phase 1c decision, not a detail.
- **It leaves out per-stream traffic that batching cannot amortise.** Per token, per
  stream: gated delta-net state, 30 layers x 32 heads x 128x128 fp32 = 60 MiB read +
  60 MiB written; and at 512K the QSA indexer scans 131,072 compressed keys x 128 dims
  in each of 10 layers (~160 MiB at 8-bit, ~320 MiB at BF16). Across 5 streams that
  is ~1.4-2.2 GiB per decode step on top of the weights - comparable to the 4-bit
  weight traffic itself. The 512K gate should be budgeted with this included.

## Measured baseline (Strata 0.2.29, engine 0.1.77, same box)

Hardware: 2x RTX 5090 (only one used), Threadripper 7960X, 123 GB RAM, PCIe 4.0 x16.
Model: Qwen4-35B-A3B Ultra, q4_lite weights, Q8_0 PLE, int8 KV, MTP drafting on.

| scenario | per-stream | aggregate | TTFT |
|---|---|---|---|
| 1 agent, 1K ctx | 196.4 tok/s | 196.4 | 0.21 s |
| 5 agents, 1K ctx | 49.1 tok/s | **207.9** | 0.90 s |
| 1 agent, 200K ctx | 175.6 tok/s | - | 59.2 s prefill (~3,380 tok/s) |
| 1 agent, 510K ctx | 136.6 tok/s | - | 196.2 s prefill (~2,600 tok/s) |

**Single stream reaches only 17.3% of roofline, and aggregate barely moves from 1 to 5
streams (196 -> 208).** A batched decode that amortised weight reads across slots would
scale far better than that. This flat curve is the headroom the engine is after.

## Where the baseline appears to lose its throughput

Observed on this box, from the engine's own logs:

1. **Aggregate does not scale with batch.** 196 -> 208 tok/s going 1 -> 5 streams means
   weight reads are not being amortised across slots. This is the single biggest lever:
   a proper batched MoE GEMV should approach the ceilings above.
2. **PLE table is read from SSD on the token path.** `--ple-io direct` is the default:
   "unbuffered SSD reads, the table never enters RAM or the file cache". 160M rows,
   128-136 B each. With 5 slots that is 5x the random-read load per step.
   *Do not "fix" this by locking it in RAM:* tested here, the 20.3 GB table plus 23.3 GB
   of pinned experts drives a 123 GB box into swap and throughput falls **5.7x**
   (196 -> 34 tok/s). A custom engine should instead keep hot n-gram rows in VRAM and
   batch the cold fetches.
3. **Expert residency spills.** 83.6% of experts in VRAM, the rest in pinned host RAM.
   Measured impact is small here (94.8% of *routed* experts were on-card, 0 drive reads),
   so this is a second-order concern.
4. **No chunked-prefill continuous batching.** Admission is one request at a time, so a
   long prefill stalls other slots. vLLM-style chunked prefill is the fix.

## Head-to-head against Strata

`bench/compare.py` runs identical scenarios against several OpenAI-compatible endpoints
and judges them against the target. An endpoint that is down is reported as
"not running", which is the expected state for this engine until the model layer lands.

```bash
python3 bench/compare.py \
  --engine "strata,http://127.0.0.1:8001/v1,qwen4-35b-a3b-ultra,$STRATA_API_KEY" \
  --engine "qwen4-ingine,http://127.0.0.1:8002/v1,qwen4" \
  --scenario 1x1024 --scenario 5x1024
```

First run, 2026-12-12 (Strata live on GPU 0, engine not yet built):

| scenario | engine | per-stream tok/s | aggregate tok/s | TTFT s | ok |
|---|---|---|---|---|---|
| 1x1024 | strata | 163.1 | 139.2 | 0.28 | 1 |
| 1x1024 | qwen4-ingine | - | - | - | not running |
| 5x1024 | strata | 40.4 | 176.4 | 0.85 | 5 |
| 5x1024 | qwen4-ingine | - | - | - | not running |

**Verdict: Strata is short of the target by 2.48x** at 5 concurrent.

Two caveats on reading this table:

- These numbers are lower than the hand-run baseline above (196 / 49.1). Same box, same
  config; the difference is run-to-run variance and a shorter sampling window
  (256 generated tokens). Treat the 2.4-2.5x gap as the stable figure, not any single
  per-stream number.
- At 1 concurrent, "aggregate" is below "per-stream" because aggregate divides by wall
  time including TTFT, while per-stream measures decode only. The two converge as
  concurrency rises.

## Acceptance test

`bench/bench.py` is the gate. It speaks the OpenAI API, streams, and reports per-stream
and aggregate tok/s plus TTFT. The build is done when:

```
python3 bench/bench.py --base-url http://127.0.0.1:8002/v1 --model qwen4 \
  --concurrency 5 --prompt-tokens 1024 --max-tokens 256
# per_stream_tok_s_median >= 100, ok == 5
```

and the same at `--prompt-tokens 500000` with 5 slots still resident.

## Basalt extract on one RTX 5090 (2026-12-12)

Published pack `jesdga/Qwen4-35B-A3B-Basalt` rev `fde27ca`, `Qwen4-35B-A3B-NVFP4.basalt`, on GPU 0 only:

```
CUDA_VISIBLE_DEVICES=0 bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --python .venv/bin/python --port 8002 \
  --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram
```

Load: 19.1 GiB on the card, n-gram table 10.7 GiB in RAM; the KV pool grows on the card to 17.6 GiB, pushing
experts to RAM as it does (expert cache hit 81-84% at 5 x 468K). GPU 1 unused. Default drafter (DFlash 2).

| scenario (`bench/bench.py`, distinct prompt per stream) | per stream median / min | aggregate | TTFT |
|---|---:|---:|---:|
| 5 x 0.9K prompt, 1K out | 380 / 297 tok/s | 1,164 tok/s | 1.0 s |
| 5 x 468K prompt, contexts already read, all 5 decoding at once, 2K out | **149 / 124 tok/s** | 520 tok/s | 3.1 s |
| 5 x 468K cold, prompts read one after another (~16 s each, ~29K tok/s) | server tg 99-181 tok/s | - | 15-83 s |

Peak GPU 0 use 31.5 GiB. Prompts are synthetic word salad (`bench.py`); drafts accepted 61-69% on them, real
code and conversation will accept differently. Cold 5 x 500K: the fifth agent waits ~80 s for the others' prompt reads.
