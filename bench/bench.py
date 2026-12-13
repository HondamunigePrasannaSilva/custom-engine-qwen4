#!/usr/bin/env python3
"""Engine-agnostic OpenAI-compatible benchmark: TTFT, decode tok/s, concurrency."""
import argparse, json, random, statistics, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

WORDS = ("river engine signal harbor lantern copper meadow circuit falcon granite orbit canvas thunder velvet "
         "compass ember glacier anchor prism willow beacon cobalt summit marble tundra quartz harvest nimbus").split()

CORPUS = None

def load_corpus(root):
    # Source files under root, concatenated with their paths: code, as an agent's context is.
    files = sorted(p for p in Path(root).rglob("*") if p.suffix in (".cpp", ".hpp", ".cu", ".cuh", ".py", ".md") and p.is_file())
    text = "".join(f"\n// ===== {p}\n" + p.read_text(errors="replace") for p in files)
    if len(text) < 1_000_000:
        sys.exit(f"--corpus {root}: only {len(text)} characters of source")
    return text

def make_prompt(approx_tokens, seed):
    # Different text from the first token on for every request, so no request shares a cached prefix with another.
    rng = random.Random(seed)
    if CORPUS:                            # a window of real code starting at a seeded offset, wrapping around
        n = approx_tokens * 3             # code is ~3 characters a token
        start = rng.randrange(len(CORPUS))
        body = (CORPUS[start:] + CORPUS)[:n]
        while len(body) < n:
            body += CORPUS[:n - len(body)]
        return f"Document {seed}.\n" + body
    out, n = [f"Document {seed}.\n"], 0
    while n < approx_tokens * 4:          # ~4 chars a token
        w = rng.choice(WORDS) + rng.choice(" " * 9 + ".,\n")
        out.append(w); n += len(w)
    return "".join(out)

def one_request(cfg, idx, results, lock):
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "user",
             "content": make_prompt(cfg["prompt_tokens"], cfg["seed"] + idx) + cfg["ask"]}
        ],
        "max_tokens": cfg["max_tokens"],
        "temperature": 0.7,
        "stream": True,
        "stream_options": {"include_usage": True},   # the true token count: a chunk can carry several tokens
    }
    if cfg.get("reasoning_effort"):
        body["reasoning_effort"] = cfg["reasoning_effort"]
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if cfg.get("api_key"):
        req.add_header("Authorization", "Bearer " + cfg["api_key"])

    t0 = time.perf_counter()
    ttft = None
    ntok = 0
    usage = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    ntok += 1
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        if isinstance(e, urllib.error.HTTPError):
            try:
                err += " | " + e.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
    total = time.perf_counter() - t0
    if usage and usage.get("completion_tokens"):
        ntok = usage["completion_tokens"]
    decode_s = max(total - (ttft or 0), 1e-9)
    with lock:
        results.append({
            "idx": idx, "error": err, "ttft_s": ttft, "total_s": total,
            "out_tokens": ntok, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "decode_tok_s": (ntok - 1) / decode_s if ntok > 1 else None,
        })

def run(cfg):
    results, lock, threads = [], threading.Lock(), []
    wall0 = time.perf_counter()
    for i in range(cfg["concurrency"]):
        t = threading.Thread(target=one_request, args=(cfg, i, results, lock))
        t.start(); threads.append(t)
    for t in threads:
        t.join()
    wall = time.perf_counter() - wall0
    ok = [r for r in results if not r["error"] and r["out_tokens"] > 0]
    bad = [r for r in results if r["error"] or r["out_tokens"] == 0]
    out = {
        "label": cfg["label"], "concurrency": cfg["concurrency"],
        "prompt_tokens_approx": cfg["prompt_tokens"], "max_tokens": cfg["max_tokens"],
        "wall_s": round(wall, 2), "ok": len(ok), "failed": len(bad),
        "total_out_tokens": sum(r["out_tokens"] for r in ok),
        "aggregate_tok_s": round(sum(r["out_tokens"] for r in ok) / wall, 1) if ok else 0.0,
    }
    if ok:
        per = [r["decode_tok_s"] for r in ok if r["decode_tok_s"]]
        ttfts = [r["ttft_s"] for r in ok if r["ttft_s"]]
        if per:
            out["per_stream_tok_s_median"] = round(statistics.median(per), 1)
            out["per_stream_tok_s_min"] = round(min(per), 1)
            out["per_stream_tok_s_max"] = round(max(per), 1)
        pts = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
        if pts:
            out["prompt_tokens_median"] = int(statistics.median(pts))
        if ttfts:
            out["ttft_s_median"] = round(statistics.median(ttfts), 2)
            out["ttft_s_max"] = round(max(ttfts), 2)
    if bad:
        out["errors"] = [b["error"] for b in bad[:3]]
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="run")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--prompt-tokens", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--api-key", default=None)
    p.add_argument("--reasoning-effort", default=None)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--seed", type=int, default=0, help="change it between runs so no run reuses another's cache")
    p.add_argument("--corpus", help="build prompts from the source files under this folder instead of random words")
    a = p.parse_args()
    global CORPUS
    if a.corpus:
        CORPUS = load_corpus(a.corpus)
    cfg = {
        "base_url": a.base_url, "model": a.model, "label": a.label,
        "concurrency": a.concurrency, "prompt_tokens": a.prompt_tokens,
        "max_tokens": a.max_tokens, "api_key": a.api_key,
        "reasoning_effort": a.reasoning_effort, "timeout": a.timeout,
        "seed": a.seed,
        "ask": ("\n\nExplain what the code above does, then write an improved version of its most complex function."
                if a.corpus else "\n\nSummarize the above in detail."),
    }
    print(json.dumps(run(cfg), indent=2))

if __name__ == "__main__":
    main()
