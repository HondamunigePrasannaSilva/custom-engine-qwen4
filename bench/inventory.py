#!/usr/bin/env python3
"""Phase 1b: build the engine's load plan from the real checkpoint metadata.

Reads config.json + model.safetensors.index.json and proves that every tensor in
the checkpoint is claimed by exactly one subsystem the engine knows how to build.
Anything unclaimed is printed: that is a gap in the engine's model coverage.

Needs only the ~7 MB of metadata, not the 60 GB of weights.
"""
import argparse, json, re, sys, collections

# Which subsystem owns a tensor. Order matters: first match wins.
RULES = [
    ("vision",        r"^model\.visual\."),
    ("mtp",           r"^mtp\."),
    ("ple",           r"per_layer|ngram|\.ple"),
    ("embedding",     r"embed_tokens|lm_head|^model\.language_model\.norm"),
    ("hyperconn",     r"hyper_connection"),
    ("linear_attn",   r"\.linear_attn\."),
    ("indexer",       r"\.indexer\."),
    ("full_attn",     r"\.self_attn\."),
    ("moe_experts",   r"\.mlp\.experts\."),
    ("moe_shared",    r"\.mlp\.shared_expert"),
    ("moe_router",    r"\.mlp\.gate\."),
    ("layernorm",     r"(input_layernorm|post_attention_layernorm|\.norm\.weight)"),
]

def classify(name):
    for sub, pat in RULES:
        if re.search(pat, name):
            return sub
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", help="directory holding config.json and the index")
    ap.add_argument("--emit", help="write the load plan to this JSON file")
    a = ap.parse_args()

    cfg = json.load(open(f"{a.snapshot}/config.json"))
    idx = json.load(open(f"{a.snapshot}/model.safetensors.index.json"))
    wm = idx["weight_map"]
    text = cfg.get("text_config", cfg)

    n_layers = text["num_hidden_layers"]
    layer_types = text.get("layer_types") or []
    full_idx = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    lin_idx  = [i for i, t in enumerate(layer_types) if t != "full_attention"]

    print(f"checkpoint   {len(wm):,} tensors in {len(set(wm.values()))} shards, "
          f"{idx.get('metadata',{}).get('total_size',0)/1e9:.1f} GB")
    print(f"layers       {n_layers}  ({len(full_idx)} full attention, {len(lin_idx)} linear)")
    print(f"full-attn at {full_idx}")
    print(f"experts      {text.get('num_experts')} total, {text.get('num_experts_per_tok')} active")
    print(f"hidden       {text.get('hidden_size')}  heads {text.get('num_attention_heads')}"
          f"  kv {text.get('num_key_value_heads')}  head_dim {text.get('head_dim')}")
    print(f"max ctx      {text.get('max_position_embeddings'):,}")

    counts = collections.Counter()
    unclaimed = []
    per_layer = collections.defaultdict(collections.Counter)
    for name in wm:
        sub = classify(name)
        if sub is None:
            unclaimed.append(name); continue
        counts[sub] += 1
        m = re.search(r"layers\.(\d+)\.", name)
        if m: per_layer[int(m.group(1))][sub] += 1

    print("\n=== tensors by subsystem ===")
    for sub, _ in RULES:
        if counts[sub]:
            print(f"{counts[sub]:7,}  {sub}")
    print(f"{sum(counts.values()):7,}  claimed")

    if unclaimed:
        print(f"\n!! {len(unclaimed)} UNCLAIMED tensors - the engine has no plan for these:")
        for n in sorted(set(re.sub(r'\.\d+\.', '.N.', x) for x in unclaimed))[:25]:
            print("   ", n)
    else:
        print("\nall tensors claimed by a known subsystem")

    # Cross-check the layer schedule against what the weights actually contain.
    print("\n=== schedule cross-check ===")
    bad = 0
    for i in range(n_layers):
        has_lin = per_layer[i]["linear_attn"] > 0
        has_full = per_layer[i]["full_attn"] > 0
        want_full = i in full_idx
        if want_full != has_full or want_full == has_lin:
            print(f"  layer {i}: config says {'full' if want_full else 'linear'}, "
                  f"weights have full={has_full} linear={has_lin}")
            bad += 1
    print("  config layer_types matches the weights" if not bad else f"  {bad} mismatches")

    if a.emit:
        plan = {
            "source": a.snapshot,
            "tensors": len(wm), "shards": sorted(set(wm.values())),
            "layers": n_layers, "full_attention_layers": full_idx,
            "linear_attention_layers": lin_idx,
            "subsystems": dict(counts),
            "unclaimed": unclaimed,
        }
        json.dump(plan, open(a.emit, "w"), indent=2)
        print(f"\nload plan written to {a.emit}")
    return 1 if unclaimed else 0

sys.exit(main())
