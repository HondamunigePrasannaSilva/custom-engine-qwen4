#!/usr/bin/env python3
"""A/B quality check of an engine change: the same long token streams scored by two builds, compared row by row.

  bench/ab_kld.py run --out results/quality/NAME [--engine bin/basalt] [--pack PACK] [--gpu 0] [engine flags...]
  bench/ab_kld.py compare results/quality/BEFORE results/quality/AFTER

`run` builds fixed token streams from the repo's source files at a pinned commit (--corpus-rev, so edits to the working
tree cannot change the text between an A and a B run), one per context length
(32K, 64K, 128K, 256K tokens), and sends each to `bin/basalt --serve` as `GEN 1 score=N score_top=K`: the stream is
read, then its last SCORED tokens are teacher-forced and every row's top-K log-probabilities are written (--ppl-out).
Long contexts are the point: the QSA indexer selects every block below 8K tokens, so a change to it shows only past that.

`compare` reports, per context and overall, the KL divergence of A to B (over the ids both rows list, plus one
leftover bucket each side: a lower bound of the full KLD), how often the top token is the same, and the mean absolute
change of the stream's next token's log-probability.
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = [32768, 65536, 131072, 262144]
SCORED = 2048
TOP = 64


def streams(pack, rev, contexts):
    sys.path[:0] = [str(ROOT), str(ROOT / "serve")]
    from serve.engine import modelfile
    from serve.server import tokenizer_of
    tok = tokenizer_of(modelfile.tokenizer_files(modelfile.ModelFile(pack)))
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True).stdout
    files = sorted(f for f in git("ls-tree", "-r", "--name-only", rev, "src").decode().split("\n")
                   if f.endswith((".cpp", ".hpp", ".cu", ".cuh")))
    text = "".join(f"// file: {f}\n{git('show', f'{rev}:{f}').decode(errors='replace')}\n" for f in files)
    ids = tok.encode(text)
    need = max(contexts) + SCORED
    if len(ids) < need:
        raise SystemExit(f"corpus has {len(ids)} tokens, need {need}")
    out = {}
    for i, c in enumerate(contexts):   # each context its own stretch of the corpus (they overlap past ~250K)
        a = (i * len(ids) // len(contexts)) % (len(ids) - c - SCORED + 1)
        out[c] = ids[a:a + c + SCORED]
    return out


def run(a, extra):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    contexts = [int(x) for x in a.contexts.split(",")]
    ss = streams(a.pack, a.corpus_rev, contexts)
    rows = out / "rows.txt"
    if rows.exists(): rows.unlink()
    log = open(out / "engine.log", "w")
    cmd = [a.engine, "--serve", "--model", a.pack, "--gpu", a.gpu, "--max-context", str(min(524288, max(contexts) + SCORED + 64)),
           "--prompt-cache", "0", "--ppl-out", str(rows)] + extra
    (out / "cmd.json").write_text(json.dumps({"cmd": cmd[1:], "corpus_rev": a.corpus_rev, "contexts": contexts, "scored": SCORED, "top": TOP}, indent=1))
    eng = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu})
    for line in eng.stdout:
        if line.startswith("READY"): break
    else: sys.exit("engine exited before READY; see " + log.name)
    prev = 0
    for c, ids in ss.items():
        t0 = time.time()
        eng.stdin.write(f"GEN 1 score={c} score_top={TOP} ppl_t=16 {','.join(map(str, ids))}\n"); eng.stdin.flush()
        for line in eng.stdout:
            if line.startswith("ERR"): sys.exit(f"context {c}: {line.strip()}")
            if line.startswith("DONE"): break
        else: sys.exit("engine exited; see " + log.name)
        size = rows.stat().st_size
        with open(rows, "rb") as f: f.seek(prev); chunk = f.read(size - prev)
        (out / f"ctx_{c}.txt").write_bytes(chunk); prev = size
        print(f"context {c}: {len(chunk.splitlines())} rows, {time.time() - t0:.0f} s", flush=True)
    eng.stdin.write("QUIT\n"); eng.stdin.flush()
    try: eng.wait(timeout=120)
    except subprocess.TimeoutExpired: eng.kill()
    rows.unlink()


def parse(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) < 5: continue
        pos, target, lpt = int(f[0]), int(f[1]), float(f[2])
        ent = {}
        for e in f[4:]:
            i, lp = e.split(":"); ent[int(i)] = float(lp)
        rows[pos] = (target, lpt, ent)
    return rows


def compare(a, b):
    tot = {"n": 0, "kld": 0.0, "same": 0, "dlp": 0.0, "kmax": 0.0}
    report = {}
    cs = sorted({int(f.stem.split('_')[1]) for f in Path(a).glob('ctx_*.txt')})
    for c in cs:
        fa, fb = Path(a) / f"ctx_{c}.txt", Path(b) / f"ctx_{c}.txt"
        if not (fa.exists() and fb.exists()): continue
        ra, rb = parse(fa), parse(fb)
        s = {"n": 0, "kld": 0.0, "same": 0, "dlp": 0.0, "kmax": 0.0}
        for pos, (ta, lpa, ea) in ra.items():
            if pos not in rb: continue
            tb, lpb, eb = rb[pos]
            common = ea.keys() & eb.keys()
            pa = {i: math.exp(ea[i]) for i in common}; pb = {i: math.exp(eb[i]) for i in common}
            la, lb = max(1e-12, 1 - sum(pa.values())), max(1e-12, 1 - sum(pb.values()))
            k = sum(p * (math.log(p) - math.log(pb[i])) for i, p in pa.items() if p > 0) + la * (math.log(la) - math.log(lb))
            s["n"] += 1; s["kld"] += max(0.0, k); s["kmax"] = max(s["kmax"], k)
            s["same"] += max(ea, key=ea.get) == max(eb, key=eb.get)
            s["dlp"] += abs(lpa - lpb)
        if s["n"]:
            report[c] = {"rows": s["n"], "kld_mean": s["kld"] / s["n"], "kld_max": s["kmax"],
                         "same_top1": s["same"] / s["n"], "mean_abs_dlogp_next": s["dlp"] / s["n"]}
            for key in ("n", "kld", "same", "dlp"): tot[key] += s[key]
            tot["kmax"] = max(tot["kmax"], s["kmax"])
    if tot["n"]:
        report["all"] = {"rows": tot["n"], "kld_mean": tot["kld"] / tot["n"], "kld_max": tot["kmax"],
                         "same_top1": tot["same"] / tot["n"], "mean_abs_dlogp_next": tot["dlp"] / tot["n"]}
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--engine", default=str(ROOT / "bin" / "basalt"))
    r.add_argument("--pack", default=str(ROOT.parent / "models" / "Qwen4-35B-A3B-Basalt" / "Qwen4-35B-A3B-NVFP4.basalt"))
    r.add_argument("--gpu", default="0")
    r.add_argument("--contexts", default=",".join(map(str, CONTEXTS)), help="comma-separated context lengths")
    r.add_argument("--corpus-rev", default="737b167", help="the commit whose src/ is the text (default: the BF16-key A/B's)")
    c = sub.add_parser("compare")
    c.add_argument("a"); c.add_argument("b")
    args, extra = ap.parse_known_args()
    if args.cmd == "run": run(args, extra)
    else: compare(args.a, args.b)
