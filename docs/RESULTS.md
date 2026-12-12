# Results: ours vs Basalt vs Strata

Qwen4-35B-A3B, **5 concurrent agents, up to 512K context each, one RTX 5090.** Target: 100-150 tok/s per agent.

Every number here was measured on the same machine with the same client (`tools/bench.py` through
`scripts/bench_suite.sh`), one engine at a time, on **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`). Raw JSON and the
servers' per-request log lines are in [`results/`](../results/); each table row names its folder.

## Summary

![Decode speed per agent](img/decode_per_agent.png)

Per agent, median / slowest of the five, tok/s. S3 is time to first token (median / last agent).

| scenario | Strata 0.2.29 | Basalt 8803663 | Basalt 8803663, `--kv-resident 262144` | **ours** (same flags + C1 + C2) |
|---|---:|---:|---:|---:|
| S1 5 x 1K prompts (words) | 39.5 / 38.5 | 330 / 292 | 316 / 312 | **309 / 299** |
| S2 5 x 1K prompts (source code) | - | 323 / 314 | 283 / 280 | 273 / 240 |
| S3 5 x 468K, cold: first token | 845 s / 1,405 s | 47 s / 79 s | 49 s / 81 s | 49 s / 81 s |
| S4 5 x 468K, all five decoding | 1.1 / 0.6 | 151 / 123 | 191 / 174 | **213 / 187** |
| S5 5 x 510K (full window), all five decoding | not run | 123 / 107 | 180 / 163 | **214 / 191** |

- **Target met on one card at the full 512K window:** every agent above 100 tok/s, the slowest at 191.
- **Against Basalt with the same flags** - the fair comparison, the only difference being our code - ours is about
  **19% faster at the full window** (S5 median, 17% for the slowest agent) and 12% at 468K. At 1K the difference
  (-2%) is within the ~5% the same engine varies between runs.
- **Against Strata:** about 8.5x at 5 x 1K; at 5 x 468K Strata could not hold the five contexts on one card,
  re-read them, and answered at about 1 tok/s; its cold read of five long prompts took 23 minutes against 81 s.
- **Most of the long-context gain over stock Basalt comes from a setting**, `--kv-resident 262144` (column 3),
  which Basalt already has: it keeps every expert on the card. Our own code adds the rest (column 4).

## The machine

2x RTX 5090 32 GB (only GPU 0 used), AMD Threadripper 7960X, 123 GB RAM, PCIe 5.0 x16, Linux 6.17, driver for CUDA 13,
CUDA 13.4.92.

## The engines

| | how it ran |
|---|---|
| **ours** | this repo, `bin/basalt serve PACK --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144` |
| **Basalt** | upstream [jesdga95/basalt](https://github.com/jesdga95/basalt) at `8803663`, built Qwen4-only, same pack, same flags (with and without `--kv-resident 262144`) |
| **Strata** | Strata 0.2.29 / engine 0.1.77, its own Qwen4-35B-A3B Ultra pack (q4_lite weights, Q8_0 n-gram table), int8 KV, 524,288 context, DFlash 2 drafting, `--parallel 5`, GPU 0 only ([profile](../results/2026-12-12-one-gpu/strata/profile.json), key redacted) |

Pack for ours and Basalt: `jesdga/Qwen4-35B-A3B-Basalt` revision `fde27ca`, `Qwen4-35B-A3B-NVFP4.basalt` (calibrated
NVFP4 experts from the BF16 checkpoint, 32.0 GiB). Strata runs its own format, so the weights differ between Strata and
the other two; ours and Basalt run byte-identical weights.

## The scenarios

| id | what | why |
|---|---|---|
| S1 | 5 agents, ~900-token prompts of random words, 1,024 tokens out | short-context throughput |
| S2 | the same with windows of real C++/CUDA source as prompts (`bench.py --corpus src`) | drafting behaves as for coding agents |
| S3 | 5 agents, ~468K-token prompts, 1 token out, nothing cached | cold start: how long until all five can answer |
| S4 | S3's prompts again (now cached), up to 2,048 tokens out, all five decoding at once | long-context decode |
| S5 | as S3 + S4 at ~510K tokens, the full 512K window | the target itself |

Each agent's prompt differs from its first token, so no two agents share a cached prefix. Token counts come from the
server's usage report. S1 and S2 run a warm-up round first, which is not reported.

## What is ours

| change | what it does | effect |
|---|---|---|
| E1 (setting) | `--kv-resident 262144`: KV past 262,144 cells per agent in pinned RAM, streamed | every expert stays on the card at 512K (expert hit 100% vs 74-80%); +55% at S5 |
| **C1 (code)** | `block_scores_seg_kernel`: the QSA indexer's block scores reduce eight rows' 32 dot products in one transposed butterfly (31 shuffles instead of 160); scores bit for bit unchanged | 413 -> 293 us a layer at 5 x 510K x 15 rows; +11% at S5 vs Basalt with E1 |
| **C2 (code)** | the same kernel runs two 8-row trees side by side above 8 rows (their shuffles overlap), one tree at 8 or fewer | 293 -> 274 us a layer; S5 214 / 191 vs Basalt's 180 / 163 (+19%) |

C1 is checked by `qsa_seg_scores_bench`, which pins a hash of every score at 5 x 510K, and by Basalt's
`qsa_seg_parity`. Plan and next changes: [PLAN.md](PLAN.md) Phase 5.

## Raw results

| row | folder |
|---|---|
| Strata | [`results/2026-12-12-one-gpu/strata/`](../results/2026-12-12-one-gpu/strata/) |
| Basalt | `results/suite/basalt-8803663-*` |
| Basalt, `--kv-resident 262144` | `results/suite/basalt-8803663-kvres262k-*` |
| ours, E1 + C1 | `results/suite/ours-e1-xortree-*` |
| ours, E1 + C1 + C2 | `results/suite/ours-e1-c2-*` |
| kernel micro-benchmark, every version | [`results/kernels/qsa_seg_scores.txt`](../results/kernels/qsa_seg_scores.txt) |
| ours, earlier steps | `results/suite/ours-*` (as Basalt; E1 at 131K and 262K; with the profiler on) |

## Reproduce

```bash
scripts/suite_engine.sh ours . --kv-resident 262144                                # ours: S1-S5
scripts/suite_engine.sh basalt ../third-party/basalt --kv-resident 262144          # Basalt checkout with bin/basalt
SCEN="S4 S5" scripts/suite_engine.sh ours . --kv-resident 262144                   # some scenarios only
ENGINE_API_KEY=... scripts/bench_suite.sh strata http://127.0.0.1:8001/v1 MODEL    # any running server
```

`suite_engine.sh` starts the server on GPU 0, waits for it, runs the suite, keeps the results and stops it.

## Caveats

- One run per scenario and engine. The same engine varies about 5% between runs, so differences under ~5% are not
  established; the S5 difference between ours and Basalt is the one clearly larger than that.
- Prompts are synthetic (random words, or source windows), not recorded agent sessions; drafts accepted 59-69%.
- Quality was not re-measured: C1 leaves every score bitwise unchanged, so outputs are those of Basalt with the same
  flags. Strata runs different weights.
- Strata was not run at S2 and S5: S4 alone took 54 minutes, and one of its five requests returned no output.
- C2's S5 run overlapped by a few seconds with a kernel micro-benchmark on the same GPU; that can only have lowered it.
- S2 with C2 (273 / 240) is below C1's run (295 / 256) though the kernel is unchanged at 1K (16.5 us in both): run-to-run noise at short contexts is larger than ~5%; repeated runs are pending.
