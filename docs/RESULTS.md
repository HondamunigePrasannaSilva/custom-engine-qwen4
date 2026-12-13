# Results: ours vs Basalt vs vLLM vs Strata

Qwen4-35B-A3B, **5 concurrent agents, up to 512K context each, one RTX 5090.** Target: 100-150 tok/s per agent.

Every number here was measured on the same machine with the same client (`tools/bench.py` through
`scripts/bench_suite.sh`), one engine at a time, on **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`). Raw JSON and the
servers' per-request log lines are in [`results/`](../results/); each table row names its folder.

## Summary

![Tokens per agent vs context](img/sweep_decode.png)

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

## Context sweep: 5 agents at 32K-512K

`scripts/bench_suite.sh LABEL URL MODEL SWEEP` (`scripts/sweep_all.sh` for every engine, `scripts/suite_vllm.sh` for
vLLM). Per context: 5 fresh prompts with 1 token out (the cold start), then the same prompts - their contexts
cached - with 2048 tokens out. GPU 0 only, one run each.

**Tokens per agent, waiting included** (all five agents' output tokens / wall time / 5), and in brackets the
median and slowest agent counted from each agent's first token:

| context | Strata 0.2.29 | vLLM qwen4 image | Basalt 8803663 | Basalt, `--kv-resident 262144` | **ours** |
|---|---|---|---|---|---|
| 32K | 15 (26 / 18) | 117 (127 / 124) | 274 (300 / 286) | 263 (278 / 250) | 260 (286 / 256) |
| 64K | 6 (10 / 9) | 71 (112 / 111) | 264 (280 / 279) | 251 (263 / 256) | 261 (281 / 267) |
| 128K | 3 (6 / 4) | 33 (141 / 115) | 241 (281 / 250) | 214 (246 / 237) | 234 (260 / 231) |
| 256K | 1 (3 / 2) | 14 (167 / 29) | 193 (233 / 208) | 185 (236 / 200) | 171 (190 / 176) |
| 512K | not run | does not fit | 96 (124 / 110) | 134 (186 / 156) | 150 (196 / 176) |

**Cold start**, seconds until the last of five fresh prompts has its first token:

| context | Strata 0.2.29 | vLLM qwen4 image | Basalt 8803663 | Basalt, `--kv-resident 262144` | **ours** |
|---|---|---|---|---|---|
| 32K | 67 | 6 | 5 | 5 | 5 |
| 64K | 155 | 13 | 9 | 10 | 10 |
| 128K | 424 | 27 | 18 | 19 | 19 |
| 256K | 1297 | 80 | 41 | 42 | 42 |
| 512K | not run | does not fit | 89 | 91 | 91 |

- **512K:** ours fastest (150 vs 134 and 96). vLLM: refused at start - one 512K request needs 5.44 GiB of KV, 3.6 GiB
  is left after its 23.2 GiB model ([log](../results/suite/vllm-512k-does-not-fit/server.log)); it ran with
  `--max-model-len 278528`, 313,103 tokens of KV in total, so from 128K it serves agents in turns (11 preemptions).
  Strata not run at 512K: at 468K it decoded about 1 tok/s.
- **256K: the sweep's 171 for ours was one slow run, not a real gap.** The server's own log had ours at 247 tok/s per
  agent there (Basalt with the same flags 233, Basalt as shipped 237); only this one point of the sweep shows a
  client/server gap (every other point agrees within 5%). Repeated three times (`results/suite/*-rep256-*`):
  ours 239 / 199 / 200, Basalt with the same flags 221 / 201 / 182 (median per agent).
- **What `--kv-resident` does cost:** prompt reading below 512K. The flag reserves each slot's 262,144 cells on the
  card at start, so a read borrows the expert cache's slots (and refills them) where Basalt's elastic KV still has
  room: cold start 5.4 vs 4.8 s at 32K, 19.1 vs 17.8 s at 128K; at 512K both borrow (91 vs 89 s).
- The 512K point here (C512K, median 196 / slowest 176) and S5 above (214 / 191) are the same scenario in two runs:
  the spread between runs is about 10%.
- Folders: `basalt-8803663-1797113984`, `basalt-8803663-kvres262k-1797113748`, `ours-e1-c2-1797113508`, `strata-1797114244`, `vllm-1797113097`.

## vLLM setup

`vllm/vllm-openai:qwen4` (vLLM 0.1.dev26393+gf247de72b), checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` (modelopt NVFP4,
43.7 GiB), the flags of this box's own vLLM service with one card: TP 1, fp8 KV and fp8 indexer KV, prefix caching,
`--max-num-seqs 5`, `--gpu-memory-utilization 0.92`; the n-gram (PLE) table in pinned host RAM (vLLM's default).
The image declares CUDA 13.2 and the driver is 13.1: run with `NVIDIA_DISABLE_REQUIRE=1`.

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
| **C1 Butterfly (code)** | `block_scores_seg_kernel`: the QSA indexer's block scores reduce eight rows' 32 dot products in one transposed butterfly (31 shuffles instead of 160); scores bit for bit unchanged | 413 -> 293 us a layer at 5 x 510K x 15 rows; +11% at S5 vs Basalt with E1 |
| **C2 Twin trees (code)** | the same kernel runs two 8-row trees side by side above 8 rows (their shuffles overlap), one tree at 8 or fewer | 293 -> 274 us a layer; S5 214 / 191 vs Basalt's 180 / 163 (+19%) |
| **C3 Half-width keys (code)** | the indexer's pooled keys stored in BF16 (FP32 before), and `block_scores_seg_kernel` gives each key block one lane that reads its 256-byte row once per run of a slot's rows | 272 -> 135 us a layer; 512K 145 -> 174 tok/s per agent (+20%); quality unchanged within noise (below) |

C1 is checked by `qsa_seg_scores_bench`, which pins a hash of every score at 5 x 510K, and by Basalt's
`qsa_seg_parity`. Plan and next changes: [PLAN.md](PLAN.md) Phase 5.

## C3 before and after

Same build flags and serving flags (`--kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident
262144`), GPU 0, runs alternating before / after (`results/suite/ours-{before,after}-idxbf16-*`). Before is commit
737b167 (C2). Cells: tokens per agent counting the wait (aggregate / 5), then (median / slowest) per agent from its
first token.

| build | run | 32K | 128K | 256K | 512K |
|---|---|---|---|---|---|
| before | `ours-before-idxbf16-1797138242` | - | 230 (261 / 240) | 205 (234 / 221) | 145 (210 / 147) |
| before | `ours-before-idxbf16-1797139714` | 253 (284 / 265) | 234 (252 / 236) | 207 (232 / 213) | 140 (199 / 184) |
| before | `ours-before-idxbf16-1797140143` | 248 (278 / 265) | 237 (254 / 241) | 179 (222 / 215) | 148 (203 / 170) |
| after | `ours-after-idxbf16-1797139931` | 263 (284 / 258) | 245 (277 / 263) | 208 (253 / 245) | 174 (206 / 189) |
| after | `ours-after-idxbf16-1797140365` | 270 (284 / 263) | 240 (275 / 230) | 196 (258 / 219) | 175 (223 / 200) |

The first before run has no 32K row (that scenario was added for the later runs).

Kernel (`qsa_seg_scores_bench`, 200 iterations, the same session): 5 x 510K x 15 rows 272 -> 135 us, 5 rows 217 ->
122 us, 5 x 262K 149 -> 54 us, 5 x 131K 71 -> 36 us, 5 x 32K 29 -> 21 us, 1K unchanged (16 us)
([`results/kernels/qsa_seg_scores.txt`](../results/kernels/qsa_seg_scores.txt)). The scores are no longer bitwise C2's: the
bench now checks sampled scores (and every row's last two blocks) against a double-precision reference on the same
BF16 keys (0 off at 1e-4 relative) and pins the new hash.

**Quality** (`tools/ab_kld.py`): fixed token streams cut from the repo's sources at commit 737b167 (so editing the
tree cannot change the text), read to 32K / 64K / 128K / 256K / 508K and then 2,047 tokens teacher-forced through
16-token verify windows; every row's top-64 log-probabilities from both builds are compared. A second run of the before
build gave identical rows (`compare-before-repeat.json`: KLD 0, 100% same top token), so every difference is the
change's.

| context | next-token loss before | after | change (95% interval) | same top token | KLD mean |
|---|---|---|---|---|---|
| 32K | 0.5236 | 0.5261 | +0.0026 (+-0.0072) | 97.6% | 0.009 |
| 64K | 0.5441 | 0.5454 | +0.0014 (+-0.0081) | 97.3% | 0.010 |
| 128K | 0.2699 | 0.2686 | -0.0013 (+-0.0052) | 98.7% | 0.004 |
| 256K | 0.7028 | 0.6912 | -0.0116 (+-0.0072) | 96.6% | 0.010 |
| 508K | 0.4585 | 0.4585 | -0.0000 (+-0.0068) | 97.5% | 0.008 |

The builds disagree on the top token about once in 40 positions without predicting the text worse: BF16 keeps FP32's
exponent range and about three significant digits, so it only changes which of two nearly equal blocks makes the
top-2048 cut. Not covered yet: a long-range retrieval test (a fact far back in a 512K context) and a direct count of
how often the selected blocks differ. The KLD is a lower bound (top-64 rows). The rows are in `results/quality/`.

Also fixed along the way (would have been bugs with BF16 keys): the restore of a saved conversation and an incremental
conversation save both assumed 4-byte keys (`slots.cpp`, `conversation_snapshot.cpp`); the tests that cover them pass.
Test suite: every QSA, commit and conversation test passes; `hc8_parity`, `prefill_hc_up_mix_test` fail on 737b167 as
well, and `pdl_order` needs `cuobjdump`, which this toolkit does not ship.

## Claude Code end to end

`tools/cc_test/cc_test.sh MODE N` runs N real Claude Code sessions (`claude -p`, Claude Code 2.1.346) at once
against the engine, each on its own scratch copy, with an empty environment and its own config directory (the
user's settings and login are not used), tools limited to file tools (and the project's test script for `fix`).
Server: GPU 0, `--kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144`, `--api-key-file`.

- **fix**: a 4-function package with 3 bugs (case and sort order in `top_words`, stray dashes in `slugify`, a lost
  last line in `wrap`); pass = all 4 tests pass and the tests are unchanged.
- **big**: 29 files of this repo's `serve/` (562 KB, ~150K tokens) must be read in full with the Read tool, then
  each file's top-level function count written to `ANSWER.json`; graded against the real counts. Each session's
  context reaches ~200K tokens (196,614 measured), five at once ~1M tokens on the card.

| run | sessions | result | per session |
|---|---|---|---|
| fix, loopback (`results/claude-code/ours-fix-20261213-132742`) | 5 at once | 5/5 pass, 7-10 turns | 8.3-10.6 s |
| big, loopback (`results/claude-code/ours-big-20261213-132753`) | 5 at once | 5/5 counts 29/29 exact; session 5 wrote `big/ANSWER.json` instead of `./ANSWER.json` and said it was in the working directory | 70-91 s, 32-36 turns |
| fix, through the machine's tailnet name, server bound to its Tailscale address (ad-hoc runner, same task) | 5 at once | 5/5 pass | 9.0-10.7 s |
| earlier ad-hoc runs: fix x1, fix x5, big x1, big x5 | | all pass, all 29/29 | big x1: 20.6 s |

Server-side, from `/metrics` during the big runs: prompts of 192K-204K tokens with 79-99% of each reused from the
conversation cache; long replies (1.7K-10K tokens) at 147-364 tok/s per agent with five agents working (the
duration includes reading the new part of the prompt), a single agent ~610 tok/s. No errors in the server log.

**Team keys** (`--users-file`, `tools/keys.py`; same tests, 5 users alice..erin with `--max-running 2` each,
admin key separate; `results/claude-code/team-*-20261213-*`): fix 5/5 in 7.9-11.9 s (one shared key before:
8.3-10.6 s), read-and-count 5/5 exact in 61-73 s (shared key before: 70-91 s; the corpus is 30 files now, since
`serve/users.py` joined it). No 429s: Claude Code never had more than 2 requests of one user in flight. Then, with
the server running: `revoke bob` made bob's key 401 at once while alice's kept 200; `enable bob` restored it; bob's
key got 403 on `/metrics` and `/unload`, the admin key 200; `usage` listed each user's requests, prompt tokens,
tokens actually read (~205K each: the rest came from the conversation cache), output tokens and busy time. Server
tests: 1,824 passed (9 new in `serve/tests/test_users.py`).

Found on the way (test setup, not the engine): Claude Code refuses edits under `~/.claude/` (scratch copies now
live in `WORK`, default `/tmp/cc-test-$USER`); `--allowed-host` only matters without `--api-key` (with a key the
Host check is off by design, since the key protects every request).

## Raw results

| row | folder |
|---|---|
| Strata | [`results/2026-12-12-one-gpu/strata/`](../results/2026-12-12-one-gpu/strata/) |
| Basalt | `results/suite/basalt-8803663-*` |
| Basalt, `--kv-resident 262144` | `results/suite/basalt-8803663-kvres262k-*` |
| ours, E1 + C1 | `results/suite/ours-e1-xortree-*` |
| ours, E1 + C1 + C2 | `results/suite/ours-e1-c2-*` |
| C3 before / after | `results/suite/ours-before-idxbf16-*`, `results/suite/ours-after-idxbf16-*` |
| C3 quality rows (before / after) | `results/quality/{before,after}-bf16idx{,-512k}/`, comparisons `results/quality/compare-*.json` |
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
- Quality: C1 and C2 leave every score bitwise unchanged, so their outputs are those of Basalt with the same flags;
  C3 changes the indexer's precision and was measured ([C3 before and after](#c3-before-and-after)). Strata runs
  different weights.
- Strata was not run at S2 and S5: S4 alone took 54 minutes, and one of its five requests returned no output.
- C2's S5 run overlapped by a few seconds with a kernel micro-benchmark on the same GPU; that can only have lowered it.
- S2 with C2 (273 / 240) is below C1's run (295 / 256) though the kernel is unchanged at 1K (16.5 us in both): run-to-run noise at short contexts is larger than ~5%; repeated runs are pending.
