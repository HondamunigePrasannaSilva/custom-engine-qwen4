#!/usr/bin/env python3
"""The README's plots, from the raw benchmark files in results/.

  uv run --with matplotlib python tools/plot_results.py        # writes docs/img/*.png

Ours is dark green; the engines it is compared with are gray, each bar named and valued on the plot itself.
Which result folder each bar reads is listed in RUNS below (the newest folder of each label is used).
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "docs" / "img"
OURS, OTHER, OTHER2, INK, MUTED, GRID = "darkgreen", "#9a9a9a", "#c4c4c4", "#1f1f1f", "#5c5c5c", "#e6e6e6"
TARGET = 100

# label shown -> (suite label, or a fixed folder), colour. Order is the bars' order, top to bottom.
RUNS = [
    ("Strata 0.2.29", "strata", OTHER2),
    ("Basalt 8803663", "basalt-8803663", OTHER2),
    ("Basalt 8803663, same flags as ours", "basalt-8803663-kvres262k", OTHER),
    ("vLLM (qwen4 image)", "vllm", OTHER2),
    ("ours", "ours-e1-c2", OURS),
]


def load(label, scen):
    """bench.py's JSON for a scenario from the newest run of that label that has it, or None.
    Strata's S1/S3/S4 ran before the suite existed: its own folder and names."""
    runs = [d for d in (RES / "suite").glob(f"{label}-*") if d.name[len(label) + 1:].isdigit()]
    runs.sort(key=lambda d: int(d.name[len(label) + 1:]), reverse=True)
    for d in runs:
        f = d / f"{scen}.json"
        if f.exists() and f.stat().st_size:   # an empty file is a run still in progress
            return json.loads(f.read_text())
    if label == "strata":
        name = {"S1": "5x1k", "S4": "5x468k-steady", "S3": "5x468k-cold"}.get(scen)
        f = RES / "2026-12-12-one-gpu" / "strata" / f"{name}.json" if name else None
        return json.loads(f.read_text()) if f and f.exists() else None
    return None


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbars(ax, rows, unit, xmax, fmt="{:.0f}", note=None):
    """rows: (name, value or None, colour, extra text). Bars named on the left, value at the bar's end."""
    names = [r[0] for r in rows]
    y = list(range(len(rows)))[::-1]
    for yi, (name, v, c, extra) in zip(y, rows):
        if v is None:
            ax.text(xmax * 0.01, yi, "not run", va="center", ha="left", fontsize=9, color=MUTED, style="italic")
            continue
        ax.barh(yi, v, height=0.62, color=c, edgecolor="white", linewidth=2)
        ax.text(v + xmax * 0.012, yi, (f"{v:.1f}" if v < 10 else fmt.format(v)) + f" {unit}" + (f"  {extra}" if extra else ""), va="center",
                ha="left", fontsize=9, color=INK, fontweight="bold" if c == OURS else "normal")
    ax.set_yticks(y, names, fontsize=9, color=INK)
    ax.set_xlim(0, xmax)
    style(ax)
    if note:
        ax.set_title(note, loc="left", fontsize=10, color=INK, pad=6)


def decode_plot():
    """Per-agent decode speed, 5 agents at once, three context lengths: median bar, slowest agent in the label."""
    scens = [("S1", "5 agents x 1K context"), ("S4", "5 agents x 468K context"), ("S5", "5 agents x 510K context (the full 512K window)")]
    fig, axes = plt.subplots(len(scens), 1, figsize=(8.6, 7.4), sharex=True)
    xmax = 420
    for ax, (scen, title) in zip(axes, scens):
        rows = []
        for name, label, c in RUNS:
            d = load(label, scen)
            med = d.get("per_stream_tok_s_median") if d else None
            mn = d.get("per_stream_tok_s_min") if d else None
            rows.append((name, med, c, (f"(slowest {mn:.1f})" if mn < 10 else f"(slowest {mn:.0f})") if mn is not None else ""))
        hbars(ax, rows, "tok/s", xmax, note=title)
        ax.axvline(TARGET, color=INK, linestyle=(0, (3, 3)), linewidth=1)
    axes[0].set_title("- - -  target: 100 tok/s per agent", loc="right", fontsize=9, color=INK, pad=6)
    axes[-1].set_xlabel("decode speed per agent, median of 5 (tok/s, higher is better)", fontsize=9, color=MUTED)
    fig.suptitle("Decode speed per agent, 5 agents at once, one RTX 5090", x=0.01, ha="left", fontsize=12,
                 color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "decode_per_agent.png", dpi=160, facecolor="white")
    plt.close(fig)


def cold_plot():
    """Cold start: time until the last of 5 agents gets its first token, 5 x 468K prompts read from nothing."""
    rows = []
    for name, label, c in RUNS:
        d = load(label, "S3")
        rows.append((name, d.get("ttft_s_max") if d else None, c, ""))
    fig, ax = plt.subplots(figsize=(8.6, 2.6))
    hbars(ax, rows, "s", 1650, note="Cold start: 5 agents x 468K prompts, until the last agent's first token")
    ax.set_xlabel("seconds (lower is better)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "cold_start.png", dpi=160, facecolor="white")
    plt.close(fig)


def kernel_plot():
    """The QSA indexer block scores (C1, C2) at 5 agents x 510K, 15 rows: microseconds a layer."""
    text = (RES / "kernels" / "qsa_seg_scores.txt").read_text()
    names = {"basalt-8803663": ("Basalt 8803663", OTHER), "C1": ("ours, C1: one transposed butterfly", OURS),
             "C2": ("ours, C2: two trees interleaved", OURS)}
    rows = []
    for part in text.split("## ")[1:]:
        key = part.split()[0]
        m = re.search(r"5 slots x 510000 cells, 15 rows: ([0-9.]+) us", part)
        if key in names and m:
            rows.append((names[key][0], float(m.group(1)), names[key][1], ""))
    fig, ax = plt.subplots(figsize=(8.6, 2.3))
    hbars(ax, rows, "us", 480, note="QSA indexer block scores, 5 agents x 510K, one layer (bit-identical output)")
    ax.set_xlabel("microseconds per layer, 10 layers per decode step (lower is better)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "indexer_scores_kernel.png", dpi=160, facecolor="white")
    plt.close(fig)


SWEEP = [32, 64, 128, 256, 512]
# contexts an engine could not serve at all on one card (see results/suite/vllm-512k-does-not-fit/server.log)
NOFIT = {"vllm": [512]}
MARKERS = {OURS: "o"}
GRAY_STYLE = ["s", "^", "D", "v", "P"]   # every other engine: gray, told apart by marker and a name at the line's end


def sweep_points(label, key, read):
    xs, ys = [], []
    for k in SWEEP:
        d = load(label, f"C{k}K-read" if read else f"C{k}K")
        v = (d.get("aggregate_tok_s") / 5 if d and d.get("aggregate_tok_s") else None) if key == "per_agent_incl_wait" \
            else (d.get(key) if d else None)
        if v is not None:
            xs.append(k); ys.append(v)
    return xs, ys


def sweep_plot(fname, title, key, read, ylabel, target=None, logy=False):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    if logy:
        ax.set_yscale("log")
    ends, gi = [], 0
    for name, label, c in RUNS:
        xs, ys = sweep_points(label, key, read)
        if not xs:
            continue
        if c == OURS:
            col, mk, lw, z = OURS, "o", 2.4, 3
        else:
            col, mk, lw, z = "#8a8a8a", GRAY_STYLE[gi % len(GRAY_STYLE)], 1.6, 2
            gi += 1
        ax.plot(xs, ys, color=col, marker=mk, markersize=7, linewidth=lw, zorder=z,
                markeredgecolor="white", markeredgewidth=1.2)
        for k in NOFIT.get(label, []):
            yb = ax.get_ylim()[0] if logy else 0
            ax.plot([k], [yb], marker="x", color=col, markersize=8, markeredgewidth=2, clip_on=False, zorder=z)
            ax.annotate(f"{name}: does not fit", (k, yb), xytext=(-6, 8), textcoords="offset points",
                        ha="right", fontsize=8, color=INK)
        ends.append([ys[-1], xs[-1], name, col])
    # names at the right end, nudged apart so they never overlap
    ends.sort()
    lo, hi = ax.get_ylim()
    if logy:
        import math
        pos = [math.log10(e[0]) for e in ends]; gap = (math.log10(hi) - math.log10(lo)) * 0.06
    else:
        pos = [e[0] for e in ends]; gap = (hi - lo) * 0.06
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for (v, x, name, col), py in zip(ends, pos):
        yv = 10 ** py if logy else py
        ax.annotate(name, (x, v), xytext=(x * 1.08, yv), fontsize=9, va="center", color=INK,
                    fontweight="bold" if col == OURS else "normal", annotation_clip=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SWEEP, [f"{k}K" for k in SWEEP])
    ax.set_xlim(28, 512 * 1.05)
    if logy:
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo * 0.8 <= t <= hi * 1.2]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_ylim(bottom=0)
    if target:
        ax.axhline(target, color=INK, linestyle=(0, (3, 3)), linewidth=1)
        ax.text(30, target, f"target {target} tok/s", fontsize=8, color=INK, va="bottom")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("context per agent (5 agents at once)", fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)
    fig.subplots_adjust(right=0.74, left=0.09, top=0.88, bottom=0.12)
    fig.savefig(OUT / fname, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    decode_plot()
    cold_plot()
    kernel_plot()
    # all five agents' tokens / wall time / 5: an engine that serves agents in turns gets no credit for the waiting
    sweep_plot("sweep_decode.png", "Tokens per agent vs context, 5 agents sharing one RTX 5090",
               "per_agent_incl_wait", False, "tok/s per agent, waiting included (higher is better)", target=TARGET)
    sweep_plot("sweep_decode_slowest.png", "Slowest of 5 agents vs context, one RTX 5090",
               "per_stream_tok_s_min", False, "tok/s, slowest agent (higher is better)", target=TARGET)
    sweep_plot("sweep_cold_start.png", "Cold start vs context: 5 fresh prompts until the last first token",
               "ttft_s_max", True, "seconds, log scale (lower is better)", logy=True)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
