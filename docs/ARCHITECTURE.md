# Qwen4-35B-A3B: what the engine must implement

Read from the real checkpoint (`Qwen/Qwen4-35B-A3B` `config.json`, revision
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`) and from the measured Strata run on this box.

## Trunk

| property | value |
|---|---|
| layers | 40 |
| hidden size | 2048 |
| attention heads | 16, `head_dim` 256 |
| KV heads | **2** (GQA 8:1) |
| vocab | 248,320 |
| experts | 256, **8 active**, `moe_intermediate_size` 512 |
| shared expert | `shared_expert_intermediate_size` 512 |
| context | 1,048,576 native (`max_position_embeddings`) |

## Layer schedule — the thing that makes 512K cheap

`layer_types` repeats `[linear, linear, linear, full]`, `full_attention_interval` 4:

- **30 linear-attention layers** (gated delta-net): `linear_num_key_heads` 16,
  `linear_num_value_heads` 32, key/value `head_dim` 128, `linear_conv_kernel_dim` 4,
  `mamba_ssm_dtype` float32. **Constant state per sequence — no growth with context.**
- **10 full-attention layers** — the only layers with a KV cache.

KV cost per token (all 10 layers, measured against Strata's published table):
`fp16 20,480 B · int8 10,560 B · fp8 10,560 B · k8v4 8,160 B · q4_0 5,760 B`

At 512K and int8: **5.16 GiB per sequence**. Five slots = 25.8 GiB.

## Pieces with no equivalent in the Inkling engine

These are the real work. None of them exist in `inkling-src/native/src/kernels`.

1. **Hyper-connections** — `hc_count` 4, `hc_lowrank` 256, `output_gate_type` sigmoid.
   Four residual streams mixed low-rank-gated per layer. (This is also precisely the
   feature that makes magnitude fall back to single-GPU: `HyperConnections(LowRankGated)`
   is excluded from its sharded path.)
2. **Gated delta-net linear attention** — 30 of 40 layers. Recurrent state, fp32 SSM,
   conv kernel 4. Entirely different from softmax attention.
3. **QSA sparse indexer** ("lightning indexer") — `indexer_budget` 2048,
   `indexer_n_heads` 4, `indexer_kv_heads` 1, `indexer_head_dim` 128,
   `indexer_compress_ratio` 4. Selects which keys the 10 full-attention layers read.
4. **PLE n-gram table** — `ngram_size` 3, `ngram_vocab_size_base` 10,000,000,
   `split_ngram_parts` 128, `ple_layer_ids` [2], `heads_per_ngram` 8.
   **160,003,086 rows of 128 values: 128 B/row as shipped (FP8 E4M3, 19.1 GiB),
   136 B/row at Q8_0 (20.3 GiB).** 128 tensors `ngram_embedding.shard_N` of
   [1,250,028 x 128]. Weights sit at `layers.1.ple` although `ple_layer_ids` is [2] -
   confirm the index convention against the reference before Phase 6.
5. **MTP head** — 1 layer, `rope_theta` 1e7, hybrid. Worth ~+44% decode (measured here:
   133 -> 191 tok/s single stream).
6. **mRoPE** — `mrope_interleaved` true, `mrope_section` [11,11,10],
   `partial_rotary_factor` 0.25.
7. **Vision tower** — multimodal; optional for a text-first v1.

## Reusable from ingine

| area | reuse |
|---|---|
| `src/serve/` | OpenAI-compatible HTTP server, SSE streaming — near-direct reuse |
| `src/text/` | chat templating, jinja, tokenizer plumbing — needs Qwen4 pre-type |
| `src/core/` | allocator, CUDA stream/graph plumbing, logging |
| `native/cmake`, build presets, CUDA toolkit bootstrap | direct reuse |
| `src/kernels/dense/gemv.cu` | pattern reusable; shapes differ |
| `src/kernels/moe/moe.cu` | **pattern** reusable, but 256x8 routing differs from Inkling |
| `src/kernels/attn/attn.cu` | only for the 10 full-attention layers, and QSA changes the read set |
| `src/kernels/draft/` | drafter scaffolding; MTP head itself is new |

Rough split: serving/text/core/build reuse well (~5k LOC). The kernel layer
(~10.5k LOC in ingine) is substantially new work for this architecture.
