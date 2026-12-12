#!/usr/bin/env python3
"""Head-to-head: this engine vs Strata (or any OpenAI-compatible server).

Runs identical scenarios against each endpoint and prints a comparison table plus
a verdict against the project target (5 concurrent agents, >=100 tok/s each).

  python3 tools/compare.py \
    --engine strata,http://127.0.0.1:8001/v1,qwen4-35b-a3b-ultra,$KEY \
    --engine ingine,http://127.0.0.1:8002/v1,qwen4 \
    --scenario 1x1024 --scenario 5x1024

An endpoint that is not up is reported as "not running", not an error: that is the
expected state for this engine until the model layer lands.
"""
import argparse, json, os, subprocess, sys, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET_PER_STREAM = 100.0
TARGET_CONCURRENCY = 5

def reachable(url, key, timeout=5):
    base = url.rstrip("/")
    for path in ("/models",):
        req = urllib.request.Request(base + path)
        if key and key != "none":
            req.add_header("Authorization", "Bearer " + key)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            return e.code in (401, 403)      # up, just needs/refuses the key
        except Exception:
            return False
    return False

def bench(engine, conc, ptok, mtok, timeout):
    name, url, model, key = engine
    cmd = [sys.executable, "-I", os.path.join(HERE, "bench.py"),
           "--base-url", url, "--model", model, "--label", name,
           "--concurrency", str(conc), "--prompt-tokens", str(ptok),
           "--max-tokens", str(mtok), "--timeout", str(timeout)]
    if key and key != "none":
        cmd += ["--api-key", key]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": (p.stderr or p.stdout).strip()[:300]}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"error": "unparseable bench output: " + p.stdout[-200:]}

def pick(d, *names):
    for n in names:
        if n in d and isinstance(d[n], (int, float)):
            return d[n]
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", action="append", required=True,
                    help="name,base_url,model[,api_key]")
    ap.add_argument("--scenario", action="append",
                    help="CONCURRENCYxPROMPTTOKENS, e.g. 5x1024 (default: 1x1024 and 5x1024)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--emit", help="write results JSON here")
    a = ap.parse_args()

    engines = []
    for spec in a.engine:
        parts = spec.split(",")
        if len(parts) < 3:
            sys.exit(f"bad --engine {spec!r}; want name,url,model[,key]")
        name, url, model = parts[0], parts[1], parts[2]
        key = parts[3] if len(parts) > 3 else None
        if key and key.startswith("$"):
            key = os.environ.get(key[1:], "")
        engines.append((name, url, model, key))

    scenarios = a.scenario or ["1x1024", "5x1024"]
    scenarios = [tuple(int(x) for x in s.lower().split("x")) for s in scenarios]

    live = {}
    print("endpoints")
    for e in engines:
        up = reachable(e[1], e[3])
        live[e[0]] = up
        print(f"  {e[0]:<12} {e[1]:<34} {'up' if up else 'NOT RUNNING'}")

    results = {}
    for conc, ptok in scenarios:
        for e in engines:
            if not live[e[0]]:
                continue
            print(f"\nrunning {e[0]}: {conc} concurrent, {ptok} prompt tokens ...",
                  flush=True)
            results[(e[0], conc, ptok)] = bench(e, conc, ptok, a.max_tokens, a.timeout)

    print("\n" + "="*78)
    print("| scenario | engine | per-stream tok/s | aggregate tok/s | TTFT s | ok |")
    print("|---|---|---|---|---|---|")
    for conc, ptok in scenarios:
        for e in engines:
            n = e[0]
            if not live[n]:
                print(f"| {conc}x{ptok} | {n} | - | - | - | not running |")
                continue
            r = results.get((n, conc, ptok), {})
            if "error" in r:
                print(f"| {conc}x{ptok} | {n} | - | - | - | ERROR |")
                continue
            ps  = pick(r, "per_stream_tok_s_median", "per_stream_tok_s", "tok_s_per_stream")
            agg = pick(r, "aggregate_tok_s", "total_tok_s", "aggregate")
            ttft= pick(r, "ttft_s_median", "ttft_s", "ttft")
            ok  = pick(r, "ok", "completed")
            fmt = lambda v, p=1: f"{v:.{p}f}" if isinstance(v, (int, float)) else "?"
            print(f"| {conc}x{ptok} | {n} | {fmt(ps)} | {fmt(agg)} | {fmt(ttft,2)} | "
                  f"{int(ok) if isinstance(ok,(int,float)) else '?'} |")

    # verdict at the target scenario
    print("\nverdict (target: %d concurrent, >=%.0f tok/s each)" % (TARGET_CONCURRENCY, TARGET_PER_STREAM))
    any_target = False
    for (n, conc, ptok), r in results.items():
        if conc != TARGET_CONCURRENCY or "error" in r:
            continue
        any_target = True
        ps = pick(r, "per_stream_tok_s_median", "per_stream_tok_s", "tok_s_per_stream")
        if ps is None:
            continue
        gap = TARGET_PER_STREAM / ps if ps else float("inf")
        state = "MEETS TARGET" if ps >= TARGET_PER_STREAM else f"short by {gap:.2f}x"
        print(f"  {n:<12} {ptok:>7} prompt tokens: {ps:6.1f} tok/s per stream  -> {state}")
    if not any_target:
        print("  no %d-concurrent result to judge" % TARGET_CONCURRENCY)

    if a.emit:
        json.dump({f"{k[0]}|{k[1]}x{k[2]}": v for k, v in results.items()},
                  open(a.emit, "w"), indent=2)
        print(f"\nresults written to {a.emit}")

main()
