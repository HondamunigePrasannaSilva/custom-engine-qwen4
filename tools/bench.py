#!/usr/bin/env python3
"""Engine-agnostic OpenAI-compatible benchmark: TTFT, decode tok/s, concurrency."""
import argparse, json, statistics, sys, threading, time, urllib.request, urllib.error

def make_prompt(approx_tokens):
    # ~4 chars/token. Unique-ish filler so prefix caching can't trivially dedupe across runs.
    base = ("The quick brown fox jumps over the lazy dog near the riverbank at dawn. "
            "Scientists recorded the measurement carefully and logged the result. ")
    reps = max(1, int(approx_tokens * 4 / len(base)) + 1)
    return (base * reps)[: approx_tokens * 4]

def one_request(cfg, idx, results, lock):
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "user",
             "content": cfg["prompt"] + f"\n\nRequest #{idx}. Summarize the above in detail."}
        ],
        "max_tokens": cfg["max_tokens"],
        "temperature": 0.7,
        "stream": True,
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
    decode_s = max(total - (ttft or 0), 1e-9)
    with lock:
        results.append({
            "idx": idx, "error": err, "ttft_s": ttft, "total_s": total,
            "out_tokens": ntok,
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
    a = p.parse_args()
    cfg = {
        "base_url": a.base_url, "model": a.model, "label": a.label,
        "concurrency": a.concurrency, "prompt_tokens": a.prompt_tokens,
        "max_tokens": a.max_tokens, "api_key": a.api_key,
        "reasoning_effort": a.reasoning_effort, "timeout": a.timeout,
        "prompt": make_prompt(a.prompt_tokens),
    }
    print(json.dumps(run(cfg), indent=2))

if __name__ == "__main__":
    main()
