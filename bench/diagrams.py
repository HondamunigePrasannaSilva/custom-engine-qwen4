"""The README's architecture diagrams, as SVG, in the diagram-design style (github.com/cathrynlavery/diagram-design):
paper background, ink text, one accent for what this repo changed, orthogonal arrows, every coordinate on a 4 px grid.

  python3 bench/diagrams.py        # writes docs/img/architecture.svg and docs/img/decode_step.svg
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
PAPER, INK, MUTED, SOFT, ACCENT, LINK = "#f5f5f5", "#2d3142", "#4f5d75", "#5a6580", "#1d6b3a", "#2e5aa8"
ACCENT_TINT = "rgba(29,107,58,0.08)"
SANS = "Geist, 'Helvetica Neue', Helvetica, Arial, 'Nimbus Sans', sans-serif"
MONO = "'Geist Mono', 'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace"
SERIF = "'Instrument Serif', Georgia, 'Times New Roman', 'DejaVu Serif', serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w: int, h: int, title: str, desc: str, slug: str):
        assert w % 4 == 0 and h % 4 == 0
        self.w, self.h, self.parts = w, h, []
        self.head = [
            f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-labelledby="{slug}-title {slug}-desc">',
            f'<title id="{slug}-title">{esc(title)}</title>',
            f'<desc id="{slug}-desc">{esc(desc)}</desc>',
            "<defs>",
            *(f'<marker id="{n}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">'
              f'<polygon points="0 0, 8 3, 0 6" fill="{c}"/></marker>'
              for n, c in (("arrow", MUTED), ("arrow-accent", ACCENT), ("arrow-link", LINK))),
            "</defs>",
            f'<rect width="100%" height="100%" fill="{PAPER}"/>',
        ]

    def add(self, s: str) -> None:
        self.parts.append(s)

    def zone(self, x, y, w, h, label):
        """A dashed boundary zone with its eyebrow inside the top edge."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="rgba(45,49,66,0.02)" '
                 f'stroke="rgba(45,49,66,0.18)" stroke-width="0.8" stroke-dasharray="4,3"/>')
        self.add(f'<text x="{x + 12}" y="{y + 18}" fill="{SOFT}" font-size="8" font-family="{MONO}" '
                 f'font-weight="500" letter-spacing="0.18em">{esc(label.upper())}</text>')

    def node(self, x, y, w, h, name, sub, tag=None, accent=False, sub2=None):
        assert all(v % 4 == 0 for v in (x, y, w, h)), (name, x, y, w, h)
        stroke, fill = (ACCENT, ACCENT_TINT) if accent else (INK, "#ffffff")
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{PAPER}"/>')
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{1.2 if accent else 1}"/>')
        cx = x + w // 2
        lines = [sub] + ([sub2] if sub2 else [])
        top = y + h // 2 - 6 * len(lines) + 2
        if tag:
            tw = 8 + 6 * len(tag)
            self.add(f'<rect x="{x + 8}" y="{y + 8}" width="{tw}" height="12" rx="2" fill="none" '
                     f'stroke="{stroke}" stroke-opacity="0.5" stroke-width="0.8"/>')
            self.add(f'<text x="{x + 8 + tw / 2}" y="{y + 17}" fill="{stroke}" font-size="7" font-family="{MONO}" '
                     f'text-anchor="middle" letter-spacing="0.08em">{esc(tag)}</text>')
            top += 6
        self.add(f'<text x="{cx}" y="{top}" fill="{INK}" font-size="13" font-weight="600" font-family="{SANS}" '
                 f'text-anchor="middle">{esc(name)}</text>')
        for i, s in enumerate(lines):
            self.add(f'<text x="{cx}" y="{top + 16 + 13 * i}" fill="{MUTED}" font-size="9.5" font-family="{MONO}" '
                     f'text-anchor="middle">{esc(s)}</text>')

    def path(self, d, kind="muted", dashed=False):
        color, marker = {"muted": (MUTED, "arrow"), "accent": (ACCENT, "arrow-accent"), "link": (LINK, "arrow-link")}[kind]
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.2" marker-end="url(#{marker})"'
                 + (' stroke-dasharray="5,4"' if dashed else "") + "/>")

    def label(self, x, y, text, anchor="middle", color=SOFT):
        """An arrow label on an opaque paper mask; (x, y) is the text baseline."""
        w = 6 * len(text) + 8
        x0 = x - w / 2 if anchor == "middle" else x - 4 if anchor == "start" else x - w + 4
        self.add(f'<rect x="{x0}" y="{y - 9}" width="{w}" height="12" rx="2" fill="{PAPER}"/>')
        self.add(f'<text x="{x}" y="{y}" fill="{color}" font-size="8.5" font-family="{MONO}" text-anchor="{anchor}" '
                 f'letter-spacing="0.04em">{esc(text)}</text>')

    def callout(self, x, y, lines, color=INK):
        for i, s in enumerate(lines):
            self.add(f'<text x="{x}" y="{y + 16 * i}" fill="{color}" font-size="14" font-style="italic" '
                     f'font-family="{SERIF}">{esc(s)}</text>')

    def legend(self, y, items):
        """The legend strip under the diagram, after a hairline."""
        self.add(f'<line x1="24" y1="{y}" x2="{self.w - 24}" y2="{y}" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>')
        self.add(f'<text x="24" y="{y + 24}" fill="{SOFT}" font-size="8" font-family="{MONO}" font-weight="500" '
                 f'letter-spacing="0.18em">LEGEND</text>')
        x = 104
        for kind, text in items:
            if kind == "accent-box":
                self.add(f'<rect x="{x}" y="{y + 15}" width="20" height="12" rx="3" fill="{ACCENT_TINT}" '
                         f'stroke="{ACCENT}" stroke-width="1.2"/>')
            elif kind == "box":
                self.add(f'<rect x="{x}" y="{y + 15}" width="20" height="12" rx="3" fill="#ffffff" stroke="{INK}"/>')
            else:
                color = {"link": LINK, "muted": MUTED, "dashed": MUTED}[kind]
                self.add(f'<line x1="{x}" y1="{y + 21}" x2="{x + 20}" y2="{y + 21}" stroke="{color}" stroke-width="1.2"'
                         + (' stroke-dasharray="5,4"' if kind == "dashed" else "") + "/>")
            self.add(f'<text x="{x + 28}" y="{y + 24}" fill="{INK}" font-size="10" font-family="{SANS}">{esc(text)}</text>')
            x += 36 + int(5.6 * len(text)) + 24

    def write(self, name):
        (OUT / name).write_text("\n".join(self.head + self.parts + ["</svg>"]) + "\n", encoding="utf-8")


def elbow(x1, y1, x2, y2, xm, r=8):
    """Right from (x1, y1) to x = xm, then up or down to y2, then right to (x2, y2): rounded corners of radius r."""
    if y1 == y2:
        return f"M {x1},{y1} H {x2}"
    s = 1 if y2 > y1 else -1
    return (f"M {x1},{y1} H {xm - r} Q {xm},{y1} {xm},{y1 + s * r} V {y2 - s * r} "
            f"Q {xm},{y2} {xm + r},{y2} H {x2}")


def architecture():
    s = Svg(1000, 504, "The inference server: from the team's Claude Code to the RTX 5090",
            "Claude Code on team PCs calls the Python server over the tailnet; it checks the key, renders the prompt and "
            "schedules up to five agents into slots of the CUDA engine, which runs decoding with a sparse-attention "
            "indexer over each agent's KV cache and a mixture-of-experts feed-forward.", "arch")
    s.zone(24, 32, 208, 380, "Team PCs · tailnet")
    s.zone(260, 32, 224, 380, "serve/ · Python, one process")
    s.zone(512, 32, 464, 380, "bin/basalt · C++/CUDA, RTX 5090")
    # arrows first
    s.path("M 216,108 H 276", "link")                                          # Claude Code -> keys
    s.label(246, 96, "HTTP")
    s.path(elbow(216, 252, 276, 132, 240), "muted", dashed=True)              # monitor -> keys
    s.label(232, 196, "admin", anchor="end")
    s.path("M 372,148 V 208")                                                  # keys -> APIs
    s.label(380, 184, "user", anchor="start")
    s.path("M 372,268 V 328")                                                  # APIs -> scheduler
    s.label(380, 304, "token ids", anchor="start")
    s.path(elbow(468, 356, 532, 236, 496))                                     # scheduler -> decode loop
    s.label(500, 300, "pipes", anchor="start")
    s.path(elbow(708, 224, 768, 108, 736))                                     # decode -> indexer
    s.path("M 708,236 H 768")                                                  # decode -> KV
    s.path(elbow(708, 248, 768, 356, 736))                                     # decode -> experts
    s.path("M 864,148 V 204", "accent")                                        # indexer -> KV
    s.label(872, 180, "top 2,048 blocks", anchor="start", color=ACCENT)
    # nodes
    s.node(40, 80, 176, 68, "Claude Code × 5", "one key per person", tag="CLIENT")
    s.node(40, 224, 176, 68, "Monitor", "terminal, admin key", tag="TUI")
    s.node(276, 80, 192, 68, "Keys and limits", "users.json · 429 · usage", tag="OURS", accent=True)
    s.node(276, 208, 192, 60, "API adapters", "/v1/messages · chat")
    s.node(276, 328, 192, 60, "Scheduler", "5 slots · prefix cache")
    s.node(532, 196, 176, 80, "Decode loop", "DFlash 2 drafts tokens,", sub2="the model checks them")
    s.node(768, 80, 192, 68, "QSA indexer", "BF16 keys · 135 µs/layer", tag="OURS", accent=True)
    s.node(768, 204, 192, 64, "KV cache · NVFP4", "256K/agent on the card", sub2="the rest in pinned RAM")
    s.node(768, 328, 192, 60, "Routed experts", "NVFP4 · 10,202 in VRAM")
    s.legend(436, [("accent-box", "changed in this repo"), ("box", "from Basalt"),
                   ("link", "HTTP over Tailscale"), ("dashed", "statistics, admin only")])
    s.write("architecture.svg")


def decode_step():
    s = Svg(1000, 424, "One decode step for five agents at 512K",
            "Each step runs 30 gated-DeltaNet layers with a fixed-size state and 10 QSA attention layers that score every 4-token block of each agent's context, keep the 2,048 best and attend over those; every "
            "layer ends in the routed experts. Times are per decode window at 5 x 512K.", "step")
    s.zone(176, 32, 568, 100, "30 of 40 layers · linear attention")
    s.zone(176, 152, 568, 196, "10 of 40 layers · QSA sparse attention")
    # arrows first
    s.path(elbow(152, 188, 196, 84, 168))                                      # tokens -> GDN
    s.path(elbow(152, 212, 196, 224, 168))                                     # tokens -> indexer
    s.path("M 380,224 H 412", "accent")                                        # indexer -> top-k
    s.path("M 540,224 H 572")                                                  # top-k -> attention
    s.path(elbow(388, 84, 776, 188, 760))                                      # GDN -> experts
    s.path(elbow(724, 224, 776, 212, 752))                                     # attention -> experts
    # nodes
    s.node(24, 164, 128, 72, "New tokens", "5 agents,", sub2="drafts + checks")
    s.node(196, 56, 192, 56, "Gated DeltaNet", "fixed state · 1.9 ms")
    s.node(196, 184, 184, 80, "Indexer scores", "every 4-token block", sub2="≈1.4 ms (was 2.8)", tag="OURS", accent=True)
    s.node(412, 196, 128, 56, "Top-k", "2,048 blocks")
    s.node(572, 196, 152, 56, "Sparse attention", "only those blocks")
    s.node(776, 164, 200, 72, "Routed experts", "NVFP4 · 3.2 ms", sub2="biggest part of a step")
    s.callout(196, 300, ["Scoring reads every agent's whole index each step,",
                         "so it grows with context; Half-width keys halved it at 512K."])
    s.callout(776, 276, ["Drafter 1.2 ms, output", "head 0.34 ms per window."], color=MUTED)
    s.legend(372, [("accent-box", "changed in this repo"), ("box", "from Basalt"), ("muted", "data flow")])
    s.write("decode_step.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    decode_step()
    print("wrote", OUT / "architecture.svg", OUT / "decode_step.svg")
