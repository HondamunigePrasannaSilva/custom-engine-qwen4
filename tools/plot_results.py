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


def newest(label):
    found = sorted((RES / "suite").glob(f"{label}-[0-9]*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    return found[-1] if found else None


def load(label, scen):
    """bench.py's JSON for a scenario, or None. Strata ran before the suite existed: its own folder and names."""
    if label == "strata":
        name = {"S1": "5x1k", "S4": "5x468k-steady", "S3": "5x468k-cold"}.get(scen)
        f = RES / "2026-12-12-one-gpu" / "strata" / f"{name}.json" if name else None
    else:
        d = newest(label)
        f = d / f"{scen}.json" if d else None
    return json.loads(f.read_text()) if f and f.exists() else None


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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    decode_plot()
    cold_plot()
    kernel_plot()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
