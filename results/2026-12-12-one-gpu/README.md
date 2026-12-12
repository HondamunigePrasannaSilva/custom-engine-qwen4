# One RTX 5090 (GPU 0 only), 2026-12-12

Raw `tools/bench.py` output (fixed version: a distinct prompt per agent, token counts from the server's usage
report). Box: 2x RTX 5090 (only GPU 0 used), Threadripper 7960X, 123 GB RAM.

## Engines

| | ours | Strata |
|---|---|---|
| code | `basalt-extract` (= Basalt `8803663`, Qwen4 only) | Strata 0.2.29, engine 0.1.77 |
| weights | `jesdga/Qwen4-35B-A3B-Basalt` rev `fde27ca`, `Qwen4-35B-A3B-NVFP4.basalt` | Qwen4-35B-A3B Ultra (q4_lite), Q8_0 PLE |
| server | `bin/basalt serve PACK --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram`, `CUDA_VISIBLE_DEVICES=0` | `strata serve --profile strata/profile.json --parallel 5` (GPU 0 only, int8 KV, 524288 context, DFlash 2) |

## Results

| scenario | file | ours, per agent median / min | Strata, per agent median / min |
|---|---|---:|---:|
| 5 x ~900-token prompts, 1K out | `*/5x1k.json` | **380 / 297 tok/s** (1,164 aggregate) | 39.5 / 38.5 tok/s (188 aggregate) |
| 5 x 468K, contexts read, all decoding, 2K out | `*/5x468k-steady.json` | **149 / 124 tok/s** (520 aggregate), first token 3.1 s | 1.1 / 0.6 tok/s (1.9 aggregate), first token 1,189 s median; 1 of 5 returned nothing; 54 min |
| 5 x 468K cold, prompts read one after another | `*/5x468k-cold.json` | first token 49 s median, **83 s** last | 845 s median, **1,405 s** last |

In `5x468k-cold.json` the per-agent figure (27 tok/s median) counts the time an agent waited while the others' prompts
were read; the server's own generation rates for that run were 99-181 tok/s (`s1..s5 done` lines below).
`5x468k-steady.json` is the clean decode measurement.

Server lines of the ours runs (`hit` = routed experts found on the card, the rest ran on the CPU):

```
cold   s1 done  pp=468372/0c 14.6s 32127t/s  tg=1024 160.0t/s acc=68% dl=2.7  ttft=14.9s  hit=84.2%  pcie=0.0%
cold   s5 done  pp=467929/0c 15.9s 29466t/s  tg=1024  98.8t/s acc=63% dl=2.6  ttft=48.6s  hit=84.4%  pcie=0.0%
cold   s3 done  pp=468229/0c 15.9s 29447t/s  tg=1024 157.7t/s acc=62% dl=2.7  ttft=31.2s  hit=84.5%  pcie=0.0%
cold   s4 done  pp=468060/0c 17.6s 26660t/s  tg=1024 137.4t/s acc=66% dl=2.6  ttft=66.3s  hit=84.5%  pcie=0.0%
cold   s2 done  pp=468023/0c 16.1s 29129t/s  tg=1024 180.8t/s acc=61% dl=2.5  ttft=82.9s  hit=81.5%  pcie=0.0%
steady s5 done  pp=468421/468417c 0.1s  tg=1185 123.7t/s acc=69% dl=2.5  ttft=3.1s  end=stop    hit=81.5%  pcie=0.0%
steady s3 done  pp=467376/467372c 0.6s  tg=1078 119.8t/s acc=64% dl=2.2  ttft=3.1s  end=stop    hit=81.5%  pcie=0.0%
steady s2 done  pp=468516/468512c 0.0s  tg=2048 164.1t/s acc=69% dl=2.9  ttft=3.1s  end=length  hit=83.3%  pcie=0.0%
steady s4 done  pp=467981/467977c 0.1s  tg=1770 152.7t/s acc=69% dl=2.5  ttft=3.1s  end=stop    hit=82.0%  pcie=0.0%
steady s1 done  pp=468171/468167c 0.1s  tg=2048 155.1t/s acc=68% dl=2.8  ttft=1.7s  end=length  hit=82.7%  pcie=0.0%
```

`*.gpu0-mem.log`: GPU 0 memory sampled during the runs (peak 31.5 GiB of 32).

Commands: [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md). From now on runs come from `scripts/bench_suite.sh`, which
writes into `results/suite/`.

Strata at 5 x 468K: it could not keep the five contexts it had just read on one card, so the decode run read most of
them again (its log shows the prompt being re-read) while the others answered at 1-4 tok/s; one request ended with no
output. The cold run's per-request prompt rate was ~2,600 tok/s against ours ~29,000.
