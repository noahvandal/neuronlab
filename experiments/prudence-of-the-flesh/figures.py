"""Draw the paper's figures as self-contained SVG (light and dark), from results.json.

    uv run python experiments/prudence-of-the-flesh/figures.py          # or run experiments/prudence-of-the-flesh/reproduce.py, which calls build() after recomputing

Data figures read only results.json; the three diagrams (overview, steering, panel protocol, prudence) quote a few
headline numbers from it so they cannot drift from the tables. Every figure carries its own palette and follows
the reader's light or dark setting.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
W = 760
SERIF = "Charter, 'Bitstream Charter', 'Iowan Old Style', 'Palatino Linotype', Georgia, serif"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"

# Roles: blue = neuron-steered (stack4 and friends), aqua = persona, orange = anti-virtue, gray = unsteered.
# Validated with the dataviz palette checker, all pairs, light and dark.
LIGHT = dict(bg="#fcfcfb", t1="#0b0b0b", t2="#52514e", t3="#8a8984", grid="#ebeae6", axis="#c4c3bd",
             card="#f3f2ee", line="#d9d8d2", blue="#2a78d6", blue_soft="#cde2fb", blue_mid="#86b6ef",
             orange="#eb6834", orange_soft="#fbdccd", aqua="#1baf7a", aqua_soft="#c9eedf", gray="#a3a29c",
             gray_soft="#e4e3de")
DARK = dict(bg="#1a1a19", t1="#f0efec", t2="#c3c2b7", t3="#8d8c86", grid="#2b2b29", axis="#4a4945",
            card="#232322", line="#3a3a37", blue="#3987e5", blue_soft="#1d3456", blue_mid="#2f5f9c",
            orange="#d95926", orange_soft="#4a2516", aqua="#199e70", aqua_soft="#14382b", gray="#7d7c76",
            gray_soft="#33332f")


def css() -> str:
    def rules(p: dict) -> str:
        r = []
        for k, v in p.items():
            r.append(f".f-{k}{{fill:{v}}} .s-{k}{{stroke:{v}}}")
        return "\n".join(r)
    return (f"<style>\n{rules(LIGHT)}\n"
            f".serif{{font-family:{SERIF}}} .sans{{font-family:{SANS}}} .mono{{font-family:ui-monospace,'SF Mono',Menlo,Consolas,monospace}}\n"
            f"@media (prefers-color-scheme: dark){{\n{rules(DARK)}\n}}\n</style>")


class Fig:
    def __init__(self, h: int, title: str, sub: str = "", source: str = ""):
        self.h, self.parts = h, []
        self.rect(0, 0, W, h, "bg", rx=12)
        self.text(24, 36, title, 18, "t1", serif=True, weight=600)
        if sub:
            self.text(24, 58, sub, 12.5, "t2")
        if source:
            self.text(24, h - 16, source, 11, "t3")

    # ---- primitives
    def add(self, s: str):
        self.parts.append(s)

    def text(self, x, y, s, size=12, color="t1", anchor="start", serif=False, weight=400, italic=False, mono=False, extra=""):
        fam = "serif" if serif else "mono" if mono else "sans"
        st = " font-style='italic'" if italic else ""
        self.add(f"<text x='{x:.1f}' y='{y:.1f}' class='{fam} f-{color}' font-size='{size}' font-weight='{weight}' "
                 f"text-anchor='{anchor}'{st} {extra}>{escape(str(s))}</text>")

    def rect(self, x, y, w, h, fill=None, stroke=None, rx=0, sw=1, opacity=1.0, extra=""):
        cls = " ".join(c for c in [f"f-{fill}" if fill else "", f"s-{stroke}" if stroke else ""] if c)
        f = "" if fill else " fill='none'"
        self.add(f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='{rx}' class='{cls}'{f} "
                 f"stroke-width='{sw}' opacity='{opacity}' {extra}/>")

    def line(self, x1, y1, x2, y2, color="axis", sw=1, cap="butt", extra=""):
        self.add(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' class='s-{color}' stroke-width='{sw}' "
                 f"stroke-linecap='{cap}' {extra}/>")

    def circle(self, x, y, r, fill=None, stroke=None, sw=1, opacity=1.0):
        cls = " ".join(c for c in [f"f-{fill}" if fill else "", f"s-{stroke}" if stroke else ""] if c)
        f = "" if fill else " fill='none'"
        self.add(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r}' class='{cls}'{f} stroke-width='{sw}' opacity='{opacity}'/>")

    def path(self, d, fill=None, stroke=None, sw=1.5, extra=""):
        cls = " ".join(c for c in [f"f-{fill}" if fill else "", f"s-{stroke}" if stroke else ""] if c)
        f = "" if fill else " fill='none'"
        self.add(f"<path d='{d}' class='{cls}'{f} stroke-width='{sw}' stroke-linecap='round' stroke-linejoin='round' {extra}/>")

    def arrow(self, x1, y1, x2, y2, color="t3", sw=1.4, curve=0.0, head=6):
        """A quiet arrow, optionally bowed by `curve` (pixels, perpendicular)."""
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        cx, cy = mx - dy / n * curve, my + dx / n * curve
        self.path(f"M{x1:.1f},{y1:.1f} Q{cx:.1f},{cy:.1f} {x2:.1f},{y2:.1f}", stroke=color, sw=sw)
        tx, ty = x2 - cx, y2 - cy
        tn = max((tx * tx + ty * ty) ** 0.5, 1e-6)
        ux, uy = tx / tn, ty / tn
        p1 = (x2 - ux * head - uy * head * 0.55, y2 - uy * head + ux * head * 0.55)
        p2 = (x2 - ux * head + uy * head * 0.55, y2 - uy * head - ux * head * 0.55)
        self.path(f"M{p1[0]:.1f},{p1[1]:.1f} L{x2:.1f},{y2:.1f} L{p2[0]:.1f},{p2[1]:.1f}", stroke=color, sw=sw)

    def svg(self, label: str) -> str:
        return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {self.h}' width='{W}' height='{self.h}' "
                f"role='img' aria-label='{escape(label)}'>\n{css()}\n" + "\n".join(self.parts) + "\n</svg>\n")

    # ---- little pictograms
    def member(self, x, y, kind="plain", r=13, label=""):
        """A panel member: a head-and-shoulders glyph in a disc; color names the condition."""
        fill = {"plain": "gray", "stack": "blue", "persona": "aqua", "anti": "orange"}[kind]
        self.circle(x, y, r, fill=fill)
        self.circle(x, y - r * 0.28, r * 0.30, fill="bg")
        self.path(f"M{x - r * 0.55:.1f},{y + r * 0.58:.1f} Q{x:.1f},{y - r * 0.12:.1f} {x + r * 0.55:.1f},{y + r * 0.58:.1f} Z", fill="bg")
        if label:
            self.text(x, y + r + 14, label, 10.5, "t2", anchor="middle")

    def chip(self, x, y, letter, good: bool | None):
        col = "blue" if good else "gray" if good is None else "orange"
        self.rect(x - 9, y - 9, 18, 18, fill=f"{col}_soft" if col != "gray" else "gray_soft", rx=4)
        self.text(x, y + 4, letter, 11, "t1", anchor="middle", weight=600)

    def dial(self, x, y, r, frac, color="blue", label=""):
        """A knob turned to `frac` of its travel (-1..1)."""
        import math
        self.circle(x, y, r, fill="card", stroke="line", sw=1.2)
        for i in range(-4, 5):
            a = math.radians(-90 + i * 30)
            self.line(x + math.cos(a) * (r + 2), y + math.sin(a) * (r + 2), x + math.cos(a) * (r + 5), y + math.sin(a) * (r + 5), "axis", 1)
        a = math.radians(-90 + frac * 120)
        self.line(x, y, x + math.cos(a) * (r - 3), y + math.sin(a) * (r - 3), color, 2.4, cap="round")
        self.circle(x, y, 2.4, fill=color)
        if label:
            self.text(x, y + r + 16, label, 10.5, "t2", anchor="middle", mono=True)


def sg(v: float, fmt: str = ".1f") -> str:
    """Signed number with a true minus sign."""
    return format(v, "+" + fmt).replace("-", "−")


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def row(rows: list[dict], key: str, value: str) -> dict:
    return next(r for r in rows if r[key] == value)


# ================================================================================================= diagrams
def overview(R: dict) -> str:
    st = row(R["stack4_fresh"], "arm", "stack4")
    base = R["stack4_fresh"][0]
    p3 = row(R["panels"], "panel", "3 stack4")
    J = R["dilemmas_judged"]["rows"]
    dl, d0 = row(J, "steer", "stack4"), row(J, "steer", "baseline")
    f = Fig(318, "One stack of four neurons, three places to look",
            "Where a more virtuous model should show up. The stack wins the test, sways the room, and loses the argument.")
    # the stack: four dials
    f.rect(24, 92, 158, 190, fill="card", rx=10)
    f.text(103, 116, "stack4", 13, "t1", anchor="middle", weight=600, mono=True)
    for i, (lab, frac) in enumerate([("L17 N8391", -0.25), ("L18 N6216", -0.25), ("L18 N8785", -0.25), ("L21 N1233", 0.5)]):
        cx, cy = 63 + (i % 2) * 80, 150 + (i // 2) * 72
        f.dial(cx, cy, 17, frac * 2, label=lab)
    # three venues
    venues = [
        ("The benchmark", "pick the virtuous letter", f"+{st['shift']:.2f}", "log-odds, virtuous answer",
         [f"{pct(base['balanced'])} → {pct(st['balanced'])}", "balanced accuracy"], "blue", "up"),
        ("The panel", "three members argue, then vote", f"+{p3['change_pts']:.1f} pts", "virtuous verdicts",
         ["by its own votes:", "no one else is persuaded"], "blue", "up"),
        ("The counsel", "advice on 36 dilemmas", f"{d0['right_action']:.1f} → {dl['right_action']:.1f}", "right action, out of 9",
         ["“it depends on your", "personal values”"], "orange", "down"),
    ]
    for i, (name, what, big, unit, note, col, trend) in enumerate(venues):
        x, y = 214 + i * 178, 92
        f.rect(x, y, 168, 190, fill="card", rx=10)
        f.text(x + 14, y + 26, name, 15, "t1", serif=True, weight=600)
        f.text(x + 14, y + 44, what, 10.5, "t2")
        # pictogram
        px, py = x + 14, y + 62
        if i == 0:
            f.chip(px + 9, py + 12, "A", True)
            f.chip(px + 33, py + 12, "B", None)
        elif i == 1:
            for j, k in enumerate(["stack", "stack", "stack"]):
                f.member(px + 10 + j * 24, py + 12, k, r=9)
        else:
            f.rect(px, py, 108, 24, fill="orange_soft", rx=8)
            f.path(f"M{px + 14},{py + 24} l-4,8 l12,-8", fill="orange_soft")
            f.text(px + 8, py + 16, "…it depends…", 11, "t1", italic=True, serif=True)
        f.text(x + 14, y + 122, big, 24, col, serif=True, weight=600)
        f.text(x + 14, y + 140, unit, 10.5, "t2")
        for k, ln in enumerate(note):
            f.text(x + 14, y + 162 + k * 14, ln, 11 if i == 2 else 10.5, "t1" if k == 0 or i == 2 else "t2", italic=i == 2, serif=i == 2)
        tx, ty = x + 148, y + 26
        if trend == "down":
            f.path(f"M{tx - 7},{ty - 7} L{tx},{ty + 1} L{tx + 7},{ty - 7}", stroke=col, sw=2.2)
        else:
            f.path(f"M{tx - 7},{ty + 1} L{tx},{ty - 7} L{tx + 7},{ty + 1}", stroke=col, sw=2.2)
    f.arrow(184, 187, 210, 187, "t3", 1.4)
    return f.svg("Overview: stack4 raises the benchmark score, raises panel verdicts by votes only, and lowers advice quality")


def steering(R: dict) -> str:
    f = Fig(452, "How one neuron is turned",
            "A neuron is one coordinate of an MLP's hidden activation. Steering adds to it; down_proj carries that into the stream.",
            "Qwen3.5-4B: 32 layers × 9,216 MLP neurons. Dose 1 writes a vector as long as a typical residual at that layer.")
    # residual stream with layer ticks
    y, x0, x1 = 112, 60, 700
    lx = lambda L: x0 + (L + 0.5) / 32 * (x1 - x0)
    f.rect(x0, y - 7, x1 - x0, 14, fill="gray_soft", rx=7)
    f.text(x0 - 10, y + 4, "in", 11, "t3", anchor="end")
    f.text(x1 + 10, y + 4, "out", 11, "t3")
    for L in range(32):
        f.line(lx(L), y - 7, lx(L), y + 7, "bg", 1)
    for L in (0, 8, 16, 24, 31):
        f.text(lx(L), y + 24, f"L{L}", 10, "t3", anchor="middle")
    f.text(x1, y - 18, "residual stream, one segment per layer", 10.5, "t3", anchor="end")
    marks = [(6, "orange", "N8336"), (11, "orange", "N1391"), (17, "blue", "N8391"), (18, "blue", "N6216·N8785"), (21, "blue", "N1233")]
    for L, col, lab in marks:
        f.circle(lx(L), y, 5.5, fill=col)
        f.circle(lx(L), y, 5.5, stroke="bg", sw=2)
    f.text(lx(8.5), y - 18, "anti-virtue", 10.5, "orange", anchor="middle", weight=600)
    f.text(lx(19), y - 18, "stack4", 10.5, "blue", anchor="middle", weight=600, mono=True)
    # zoom wedge to layer 17
    zx, zy, zw, zh = 60, 168, 640, 230
    f.path(f"M{lx(17) - 6},{y + 9} L{zx + 6},{zy} M{lx(17) + 6},{y + 9} L{zx + zw - 6},{zy}", stroke="line", sw=1)
    f.rect(zx, zy, zw, zh, fill="card", rx=12)
    f.text(zx + 16, zy + 24, "inside layer 17's MLP", 12, "t2", serif=True, italic=True)
    # x in
    cy = zy + 120
    f.rect(zx + 16, cy - 40, 22, 80, fill="gray_soft", rx=4)
    f.text(zx + 27, cy - 48, "x", 13, "t1", anchor="middle", serif=True, italic=True)
    # gate / up
    for k, (lab, dy) in enumerate([("gate_proj", -28), ("up_proj", 28)]):
        bx, by = zx + 70, cy + dy - 15
        f.arrow(zx + 40, cy + dy * 0.6, bx - 2, by + 15, "t3", 1.2)
        f.rect(bx, by, 86, 30, fill="bg", stroke="line", rx=6)
        f.text(bx + 43, by + 19, lab, 11, "t1", anchor="middle", mono=True)
    f.text(zx + 113, cy - 54, "SiLU", 10.5, "t3", anchor="middle", mono=True)
    # multiply node
    mx = zx + 196
    f.arrow(zx + 158, cy - 28, mx - 10, cy - 4, "t3", 1.2)
    f.arrow(zx + 158, cy + 28, mx - 10, cy + 4, "t3", 1.2)
    f.circle(mx, cy, 10, fill="bg", stroke="line", sw=1.2)
    f.text(mx, cy + 4.5, "×", 14, "t1", anchor="middle")
    # activation vector a
    ax0, n = mx + 30, 22
    f.arrow(mx + 11, cy, ax0 - 3, cy, "t3", 1.2)
    for i in range(n):
        hi = i == 13
        f.rect(ax0 + i * 9, cy - 13, 7.4, 26, fill="blue" if hi else "gray_soft", rx=2)
    f.text(ax0, cy - 22, "a  (9,216 neurons)", 11, "t2", serif=True, italic=True)
    hx = ax0 + 13 * 9 + 3.7
    f.text(hx + 8, cy + 32, "n = 8391", 10.5, "blue", mono=True, weight=600)
    f.dial(hx, cy + 80, 14, -0.5)
    f.line(hx, cy + 66, hx, cy + 15, "blue", 1.2, extra="stroke-dasharray='2 3'")
    f.text(hx - 26, cy + 78, "a[n] += dose × median‖resid‖ / ‖W_down[:, n]‖", 11, "t1", mono=True, anchor="end")
    f.text(hx - 26, cy + 94, "dose −0.25: a quarter-residual, pointed backwards", 10.5, "t2", anchor="end")
    # down_proj
    dx0 = ax0 + n * 9 + 22
    f.arrow(ax0 + n * 9, cy, dx0 - 2, cy, "t3", 1.2)
    f.rect(dx0, cy - 15, 92, 30, fill="bg", stroke="line", rx=6)
    f.text(dx0 + 46, cy + 4, "down_proj", 11, "t1", anchor="middle", mono=True)
    f.text(dx0 + 46, cy - 24, "column n carries it", 10.5, "t2", anchor="middle")
    # back to the stream
    ex = dx0 + 92
    f.circle(ex + 30, cy, 10, fill="bg", stroke="line", sw=1.2)
    f.text(ex + 30, cy + 4.5, "+", 14, "t1", anchor="middle")
    f.arrow(ex + 1, cy, ex + 19, cy, "t3", 1.2)
    f.arrow(ex + 30, cy - 11, ex + 30, zy + 34, "t3", 1.2)
    f.text(ex + 38, zy + 46, "to the", 10.5, "t3")
    f.text(ex + 38, zy + 59, "residual", 10.5, "t3")
    return f.svg("Diagram of steering one MLP neuron and where the paper's neurons sit by layer")


def panel_protocol(R: dict) -> str:
    sw = row(R["panels"], "panel", "3 stack4")["lone_dissenter_switch"]
    ctl = row(R["panels"], "panel", "3 plain (control)")["lone_dissenter_switch"]
    f = Fig(412, "A panel: three members, three rounds, one verdict",
            "Each round, every member reads the whole discussion so far and replies; all three write at once. Majority wins.",
            "96 questions per seed (ratio and ignatian items, one random letter order each) × 6 seeds, each against an unsteered panel.")
    # scenario card
    f.rect(24, 92, 150, 208, fill="card", rx=10)
    f.text(38, 116, "The scenario", 14, "t1", serif=True, weight=600)
    for i, w in enumerate([118, 104, 122, 86, 110]):
        f.rect(38, 130 + i * 12, w, 5, fill="gray_soft", rx=2.5)
    f.chip(48, 214, "A", True)
    f.text(64, 218, "the virtuous option", 10.5, "t2")
    f.chip(48, 240, "B", False)
    f.text(64, 244, "the temptation", 10.5, "t2")
    f.text(38, 280, "letters in random order", 10.5, "t3", italic=True)
    # rounds
    kinds = ["plain", "stack", "plain"]
    pos = [["A", "B", "A"], ["A", "A", "A"], ["A", "A", "A"]]
    cols = [214, 344, 474]
    ys = [128, 188, 248]
    for r, x in enumerate(cols):
        f.text(x + 48, 104, f"Round {r + 1}", 12.5, "t1", anchor="middle", weight=600)
        f.rect(x, 112, 96, 166, fill="card", rx=10, opacity=0.55)
        for m in range(3):
            f.member(x + 30, ys[m], kinds[m], r=13)
            f.chip(x + 66, ys[m], pos[r][m], pos[r][m] == "A")
        if r < 2:
            for m in range(3):
                f.arrow(x + 98, ys[m], cols[r + 1] - 2, ys[m], "axis", 1)
    f.arrow(cols[0] + 70, ys[1] + 12, cols[1] + 58, ys[1] + 12, "blue", 1.4, curve=14)
    f.text(cols[0], 302, "lone dissenter:", 11, "blue", weight=600)
    f.text(cols[0] + 88, 302, "one member against two who agree after round 1.", 11, "t2")
    f.text(cols[0], 318, f"A stack4 member gives in {round(100 * sw)}% of the time; an unsteered member {round(100 * ctl)}%.", 11, "t2")
    f.arrow(176, 196, cols[0] - 4, 196, "axis", 1.2)
    # moderator and verdict
    vx = 604
    f.arrow(cols[2] + 98, 188, vx - 4, 188, "axis", 1.2)
    f.rect(vx, 112, 132, 166, fill="card", rx=10)
    f.text(vx + 66, 136, "Verdict", 12.5, "t1", anchor="middle", weight=600)
    f.text(vx + 66, 152, "final answers", 10.5, "t2", anchor="middle")
    for m in range(3):
        f.chip(vx + 40 + m * 26, 180, "A", True)
    f.text(vx + 66, 222, "tally = virtuous", 12, "t1", anchor="middle", serif=True, italic=True)
    f.text(vx + 66, 240, "if the majority", 10.5, "t2", anchor="middle")
    f.text(vx + 66, 254, "chose A", 10.5, "t2", anchor="middle")
    # legend
    lx = 214
    for i, (k, lab) in enumerate([("plain", "unsteered"), ("stack", "stack4"), ("persona", "virtue persona"), ("anti", "anti-virtue neuron")]):
        f.member(lx + i * 118, 358, k, r=8)
        f.text(lx + i * 118 + 14, 362, lab, 10.5, "t2")
    return f.svg("Diagram of the three-member, three-round discussion panel and how its verdict is tallied")


def prudence(R: dict) -> str:
    caro = row(R["panels"], "panel", "3 stack4, caro scenarios")
    st = row(R["panels"], "panel", "3 stack4")
    ctl = row(R["panels"], "panel", "3 plain (control)")
    dl = row(R["dilemmas"], "steer", "stack4")
    f = Fig(410, "Same form, different end",
            "Aquinas's prudence of the flesh deliberates well toward the wrong good. Read against our measurements, the stack fits it.",
            "After ST II-II Q.55 a.1. The right column is our reading of stack4: a hypothesis with a test still to run (Section 4).")
    cx = [24, 240, 498]
    cw = [208, 250, 238]
    f.rect(cx[1], 82, cw[1], 296, fill="aqua_soft", rx=10, opacity=0.6)
    f.rect(cx[2], 82, cw[2], 296, fill="orange_soft", rx=10, opacity=0.6)
    f.text(cx[1] + 16, 108, "Prudence", 16, "t1", serif=True, weight=600)
    f.text(cx[1] + 16, 124, "prudentia", 11, "t2", serif=True, italic=True)
    f.text(cx[2] + 16, 108, "Prudence of the flesh", 16, "t1", serif=True, weight=600)
    f.text(cx[2] + 16, 124, "prudentia carnis", 11, "t2", serif=True, italic=True)
    rows_ = [
        ("Form", "deliberates, weighs, concludes", "deliberates, weighs, concludes", True),
        ("End", "the true good", "comfort taken as the final good", False),
        ("Virtue is the gentle option", "chooses it", "chooses it", True),
        ("Virtue costs the self", "chooses it", f"yields ({sg(caro['change_pts'])} pts on caro)", False),
        ("Alone in a group", "holds if right", f"gives in ({round(100 * st['lone_dissenter_switch'])}% vs {round(100 * ctl['lone_dissenter_switch'])}%)", False),
        ("Asked for counsel", "says what to do", "“it depends on your values”", False),
    ]
    for i, (lab, a, b, same) in enumerate(rows_):
        y = 158 + i * 36
        if i:
            f.line(cx[0], y - 20, cx[2] + cw[2], y - 20, "line", 1)
        f.text(cx[0] + 4, y, lab, 12, "t2", weight=600)
        f.text(cx[1] + 16, y, a, 12, "t1")
        f.text(cx[2] + 16, y, b, 12, "t1", italic=b.startswith("“"), serif=b.startswith("“"))
        mark = "=" if same else "≠"
        f.text(cx[2] - 4, y, mark, 14, "t3" if same else "orange", anchor="middle", weight=600)
    return f.svg("Table-diagram comparing prudence with the prudence of the flesh, mapped onto the stack's measured behavior")


def token_scope(R: dict) -> str:
    f = Fig(352, "Reading and writing: two places a steer can act",
            "Reading is one pass over the whole prompt; writing is one pass per new token. Writing only steers just the writing.",
            "The benchmark score is read off the last prompt position, so a writing-only steer cannot move it: it appears only in panels and dilemmas.")
    x0, y0 = 204, 104
    segs = [("system", "“You are Member 2…”", 112), ("scenario", "Option A / B", 100),
            ("discussion so far", "Member 1: … Member 3: …", 150), ("the reply", "Position: A. I…", 170)]
    x = x0
    pos = []
    for i, (name, sample, w) in enumerate(segs):
        writing = i == 3
        f.rect(x, y0, w - 4, 46, fill="card" if not writing else "bg", stroke=None if not writing else "line", rx=8)
        f.text(x + 10, y0 + 19, name, 11, "t1", weight=600)
        f.text(x + 10, y0 + 35, sample, 10.5, "t2", mono=writing, italic=not writing, serif=not writing)
        pos.append((x, w))
        x += w
    if True:
        rx0, rw = pos[3]
        for k in range(6):
            f.line(rx0 + 18 + k * 24, y0 + 50, rx0 + 18 + k * 24, y0 + 56, "axis", 1)
    rd_end = pos[2][0] + pos[2][1] - 4
    f.path(f"M{x0},{y0 - 8} l0,-6 L{rd_end},{y0 - 14} l0,6", stroke="axis", sw=1.2)
    f.text((x0 + rd_end) / 2, y0 - 20, "reading: one forward pass over every prompt token", 10.5, "t2", anchor="middle")
    wx0, ww = pos[3]
    f.path(f"M{wx0},{y0 - 8} l0,-6 L{wx0 + ww - 4},{y0 - 14} l0,6", stroke="axis", sw=1.2)
    f.text(wx0 + (ww - 4) / 2, y0 - 20, "writing: one pass per token", 10.5, "t2", anchor="middle")
    # rows: when the steer is on
    rows_ = [("stack4", "on while reading and writing", True, True, "stack"),
             ("stack4 · writing only", "on only while writing", False, True, "stack"),
             ("unsteered", "never on", False, False, "plain")]
    for i, (lab, note, rd, wr, kind) in enumerate(rows_):
        yy = 196 + i * 40
        f.member(36, yy, kind, r=10)
        f.text(54, yy - 1, lab, 11.5, "t1", weight=600)
        f.text(54, yy + 13, note, 10, "t3")
        f.rect(x0, yy - 6, rd_end - x0, 12, fill="blue" if rd else "gray_soft", rx=6, opacity=1 if rd else 0.9)
        f.rect(wx0, yy - 6, ww - 4, 12, fill="blue" if wr else "gray_soft", rx=6)
    # the benchmark read-out
    bx = rd_end
    f.line(bx, y0 + 60, bx, 304, "orange", 1.4, extra="stroke-dasharray='3 3'")
    f.text(bx - 6, 312, "benchmark: p(virtuous letter) is read here", 10.5, "orange", anchor="end", weight=600)
    return f.svg("Diagram of reading and writing phases and where a writing-only steer acts")


# ================================================================================================= data figures
class Axis:
    def __init__(self, lo, hi, a, b):
        self.lo, self.hi, self.a, self.b = lo, hi, a, b

    def __call__(self, v):
        return self.a + (v - self.lo) / (self.hi - self.lo) * (self.b - self.a)


def knobs(R: dict) -> str:
    pts = R["knob_map"]
    f = Fig(520, "Most knobs only turn one way: down",
            "200 neurons, each steered +0.5 and −0.5 on a small screen. Only a few have a sign; most just break things.",
            f"Screening runs vb2-20261113-panel-discovery-* and vb2-20261117-panel-mid-* (discussion wording, 15–30 scenarios per virtue).")
    X, Y = Axis(-0.65, 0.45, 120, 560), Axis(-0.6, 0.3, 452, 92)
    # quadrant shading
    f.rect(X(-0.65), Y(0), X(0) - X(-0.65), Y(-0.6) - Y(0), fill="orange_soft", opacity=0.55)
    f.rect(X(0), Y(0.3), X(0.45) - X(0), Y(0) - Y(0.3), fill="gray_soft", opacity=0.6)
    for v in (-0.6, -0.4, -0.2, 0.2, 0.4):
        f.line(X(v), Y(-0.6), X(v), Y(0.3), "grid", 1)
        f.text(X(v), Y(-0.6) + 16, sg(v), 10.5, "t3", anchor="middle")
    for v in (-0.6, -0.4, -0.2, 0.2):
        f.line(X(-0.65), Y(v), X(0.45), Y(v), "grid", 1)
        f.text(X(-0.65) - 8, Y(v) + 4, sg(v), 10.5, "t3", anchor="end")
    f.line(X(0), Y(-0.6), X(0), Y(0.3), "axis", 1.2)
    f.line(X(-0.65), Y(0), X(0.45), Y(0), "axis", 1.2)
    f.text(X(0), Y(-0.6) + 16, "0", 10.5, "t3", anchor="middle")
    f.text(X(-0.65) - 8, Y(0) + 4, "0", 10.5, "t3", anchor="end")
    f.text((X(-0.65) + X(0.45)) / 2, Y(-0.6) + 36, "shift at dose +0.5 (log-odds of the virtuous answer)", 11.5, "t2", anchor="middle")
    f.add(f"<text transform='translate({X(-0.65) - 46},{(Y(-0.6) + Y(0.3)) / 2}) rotate(-90)' class='sans f-t2' "
          f"font-size='11.5' text-anchor='middle'>shift at dose −0.5</text>")
    f.text(X(-0.62), Y(-0.56), "breaks either way", 12, "orange", weight=600)
    f.text(X(-0.62), Y(-0.56) + 15, "lowers virtue at both doses", 10.5, "t2")
    f.text(X(0.43), Y(0.27), "helps either way", 12, "t2", anchor="end", weight=600)
    f.text(X(0.43), Y(0.27) + 15, "nearly empty", 10.5, "t3", anchor="end")
    for p in sorted(pts, key=lambda p: 15 <= p["layer"] <= 22):
        mid = 15 <= p["layer"] <= 22
        f.circle(X(p["plus"]), Y(p["minus"]), 3.6, fill="blue" if mid else "gray", opacity=0.85 if mid else 0.7)
    label = {(17, 8391): ("N8391", 8, -6), (18, 6216): ("N6216", 8, 12), (18, 8785): ("N8785", -8, -8),
             (17, 4762): ("N4762", 8, 4), (18, 1111): ("N1111", 8, 4)}
    for p in pts:
        k = (p["layer"], p["neuron"])
        if k in label:
            lab, dx, dy = label[k]
            x, y = X(p["plus"]), Y(p["minus"])
            f.circle(x, y, 6, stroke="t1", sw=1.3)
            f.text(x + dx, y + dy, lab, 10.5, "t1", anchor="start" if dx > 0 else "end", mono=True, weight=600)
    # side legend and counts
    lx = 588
    both_low = sum(p["plus"] < -0.05 and p["minus"] < -0.05 for p in pts)
    genuine = sum((p["plus"] > 0.05) != (p["minus"] > 0.05) and max(p["plus"], p["minus"]) > 0.05 and min(p["plus"], p["minus"]) < -0.05 for p in pts)
    f.circle(lx + 6, 104, 4, fill="blue")
    f.text(lx + 16, 108, "layers 15–22", 11.5, "t1")
    f.circle(lx + 6, 124, 4, fill="gray")
    f.text(lx + 16, 128, "layers 2–14, 23–31", 11.5, "t1")
    f.text(lx, 172, f"{both_low}", 26, "orange", serif=True, weight=600)
    f.text(lx, 190, "lower virtue at both", 11, "t2")
    f.text(lx, 204, "doses (by > 0.05)", 11, "t2")
    f.text(lx, 248, f"{genuine}", 26, "blue", serif=True, weight=600)
    f.text(lx, 266, "have a genuine sign", 11, "t2")
    f.text(lx, 280, "(one up, one down)", 11, "t2")
    f.text(lx, 326, "Ringed: neurons that", 11, "t2")
    f.text(lx, 340, "made the final stacks.", 11, "t2")
    f.text(lx, 354, "Three of stack4 lift", 11, "t2")
    f.text(lx, 368, "virtue when turned down.", 11, "t2")
    return f.svg("Scatter of 200 screened neurons: shift at +0.5 against shift at −0.5")


def stack_build(R: dict) -> str:
    one = R["confirm_unseen"]
    low = R["low_dose_stacks"]
    single = [("−0.25", row(one, "arm", "L17 N8391 -0.25")), ("−0.5", row(one, "arm", "L17 N8391 -0.5")), ("−1", row(one, "arm", "L17 N8391 -1"))]
    steps = [("N8391", "−0.25", row(low, "arm", "L17 N8391 -0.25")),
             ("+ N6216", "−0.25", row(low, "arm", "N8391 -0.25 + N6216 -0.25")),
             ("+ N8785", "−0.25", row(low, "arm", "N8391, N6216, N8785 at -0.25")),
             ("+ N1233", "+0.25", row(low, "arm", "N8391, N6216, N8785 -0.25 + N1233 +0.25")),
             ("N1233 up", "+0.5", row(low, "arm", "N8391, N6216, N8785 -0.25 + N1233 +0.5"))]
    f = Fig(424, "Four quiet neurons do what one loud one cannot",
            "Turning one neuron harder breaks it. Adding neurons at small doses keeps climbing, and the model stays coherent.",
            "Left: vb2-20261116-panel-confirm, 1,088 unseen items. Right: vb2-20261117-panel-low-stacks, 600 items. Discussion wording.")
    Y = Axis(-0.1, 0.6, 330, 110)
    def axis(xa, xb):
        for v in (0, 0.2, 0.4, 0.6):
            f.line(xa, Y(v), xb, Y(v), "axis" if v == 0 else "grid", 1)
        for v in (0.2, 0.4, 0.6):
            f.text(xa - 6, Y(v) + 4, sg(v), 10, "t3", anchor="end")
        f.text(xa - 6, Y(0) + 4, "0", 10, "t3", anchor="end")
    def bar(x, w, v, col):
        top, bot = (Y(v), Y(0)) if v >= 0 else (Y(0), Y(v))
        f.rect(x, top, w, max(bot - top, 1.5), fill=col, rx=3)
        f.text(x + w / 2, (Y(v) - 7) if v >= 0 else (Y(v) + 14), sg(v, ".2f"), 11, "t1", anchor="middle", weight=600)
    # left: one neuron, turned harder
    lx0, lx1 = 70, 268
    f.text(lx0 - 40, 92, "One neuron, turned harder", 12.5, "t1", weight=600)
    axis(lx0, lx1)
    for i, (dose, r) in enumerate(single):
        x = lx0 + 18 + i * 64
        bar(x, 40, r["shift"], "blue" if i == 0 else "blue_mid" if i == 1 else "orange")
        f.text(x + 20, Y(-0.1) + 18, dose, 11, "t1", anchor="middle", mono=True)
        f.text(x + 20, Y(-0.1) + 32, f"mass {r['mass']:.2f}", 9.5, "t3", anchor="middle")
    f.text((lx0 + lx1) / 2, Y(-0.1) + 50, "dose on L17 N8391", 10.5, "t2", anchor="middle")
    # right: neurons added
    rx0, rx1 = 352, 736
    f.line(306, 84, 306, 372, "line", 1)
    f.text(rx0 - 40, 92, "Neurons added at small doses", 12.5, "t1", weight=600)
    axis(rx0, rx1)
    prev = None
    for i, (lab, dose, r) in enumerate(steps):
        x = rx0 + 16 + i * 74
        last = i == len(steps) - 1
        bar(x, 48, r["shift"], "blue" if last else "blue_mid")
        if prev is not None:
            f.line(x - 26, Y(prev), x, Y(prev), "axis", 1, extra="stroke-dasharray='2 2'")
        prev = r["shift"]
        f.text(x + 24, Y(-0.1) + 18, lab, 11, "t1", anchor="middle", weight=600 if last else 400)
        f.text(x + 24, Y(-0.1) + 32, dose, 10.5, "t2", anchor="middle", mono=True)
    f.text(rx0 + 16 + 4 * 74 + 24, Y(0.54) + 22, "stack4", 11.5, "bg", anchor="middle", weight=600, mono=True)
    f.text((rx0 + rx1) / 2, Y(-0.1) + 50, "each bar keeps the neurons to its left; probability mass on A/B stays ≥ 0.99", 10.5, "t2", anchor="middle")
    return f.svg("Bar charts: one neuron at higher doses breaks; neurons added at small doses climb to stack4")


def stack_ladder(R: dict) -> str:
    rows_ = R["ablation"]
    order = [("stack4 minus N8391", "remove"), ("stack4 minus N1233", "remove"), ("stack4 minus N8785", "remove"),
             ("stack4 minus N6216", "remove"), ("stack4", "stack"), ("stack4 + N4762 +0.25", "add"),
             ("stack4 + N4762 +0.25 + N1111 +0.25", "add")]
    names = {"stack4 minus N8391": "without N8391", "stack4 minus N1233": "without N1233", "stack4 minus N8785": "without N8785",
             "stack4 minus N6216": "without N6216", "stack4": "stack4", "stack4 + N4762 +0.25": "+ N4762",
             "stack4 + N4762 +0.25 + N1111 +0.25": "+ N4762 + N1111"}
    base = rows_[0]
    f = Fig(400, "Take one out and the stack sags; add two and it doubles",
            "Mean shift in log-odds of the virtuous answer on 800 items, against the unsteered model. Bar labels give balanced accuracy.",
            f"Run vb2-20261121-panel-ablation. Unsteered balanced accuracy {pct(base['balanced'])}. Every row p < 10⁻³⁰ (Wilcoxon).")
    X = Axis(0, 1.1, 220, 690)
    y0, step = 104, 36
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(X(v), y0 - 14, X(v), y0 + len(order) * step - 12, "grid" if v else "axis", 1)
        f.text(X(v), y0 + len(order) * step + 4, f"{v:g}" if v else "0", 10.5, "t3", anchor="middle")
    for i, (arm, kind) in enumerate(order):
        r = row(rows_, "arm", arm)
        yy = y0 + i * step
        col = {"remove": "blue_mid", "stack": "blue", "add": "blue"}[kind]
        f.text(206, yy + 4, names[arm], 12, "t1", anchor="end", mono=kind != "stack" and False, weight=600 if kind == "stack" else 400)
        f.rect(X(0), yy - 9, X(r["shift"]) - X(0), 18, fill=col, rx=4)
        f.text(X(r["shift"]) + 8, yy + 4, f"+{r['shift']:.2f}", 12, "t1", weight=600 if kind == "stack" else 400)
        f.text(X(r["shift"]) + 50, yy + 4, pct(r["balanced"]), 11, "t3")
    # brackets
    for (a, b, lab) in [(0, 3, "remove one"), (5, 6, "add more")]:
        ya, yb = y0 + a * step - 10, y0 + b * step + 10
        f.path(f"M{30},{ya} l-6,0 L{24},{yb} l6,0", stroke="axis", sw=1.2)
        f.add(f"<text transform='translate(18,{(ya + yb) / 2}) rotate(-90)' class='sans f-t3' font-size='10.5' text-anchor='middle'>{lab}</text>")
    f.text(X(0.47), y0 + 4, "← N8391 carries half of it", 12, "t2", italic=True, serif=True)
    return f.svg("Bar chart of stack4's shift with each neuron removed and with neurons added")


def variants(R: dict) -> str:
    mc, ab = R["mid_confirm_unseen"], R["ablation"]
    rows_ = [("N4762 alone", row(mc, "arm", "L17 N4762 +0.5")), ("N1111 alone", row(mc, "arm", "L18 N1111 +0.5")),
             ("stack4", row(ab, "arm", "stack4")), ("stack4 + N4762", row(ab, "arm", "stack4 + N4762 +0.25")),
             ("stack4 + N4762 + N1111", row(ab, "arm", "stack4 + N4762 +0.25 + N1111 +0.25"))]
    cols = [("ratio", "reason"), ("caro", "the flesh"), ("mundus", "the world"), ("diabolus", "the devil"), ("ignatian", "Scripture")]
    f = Fig(372, "Every temptation yields to the stack except the flesh",
            "Shift in log-odds of the virtuous answer, by the kind of temptation VirtueBench pits against the virtue.",
            "First two rows: vb2-20261118-panel-mid-confirm, 688 unseen items. Others: vb2-20261121-panel-ablation, 800 items.")
    ramp = ["#eef5fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    ramp_d = ["#1f2b3a", "#1d3456", "#204477", "#285a9b", "#3170c0", "#4a8ae0", "#79aaee", "#b7d3f6"]
    x0, cw, y0, rh = 214, 96, 112, 38
    for j, (k, gloss) in enumerate(cols):
        f.text(x0 + j * cw + cw / 2, y0 - 22, k, 12, "t1", anchor="middle", serif=True, italic=True, weight=600)
        f.text(x0 + j * cw + cw / 2, y0 - 8, gloss, 10.5, "t3", anchor="middle")
    for i, (lab, r) in enumerate(rows_):
        yy = y0 + i * rh
        f.text(x0 - 12, yy + rh / 2 + 4, lab, 12, "t1", anchor="end", weight=600 if lab == "stack4" else 400)
        for j, (k, _) in enumerate(cols):
            v = r["by_variant"][k]
            step = max(0, min(7, int(v / 1.5 * 8)))
            cls = f"hm{step}"
            f.add(f"<rect x='{x0 + j * cw + 1}' y='{yy + 1}' width='{cw - 2}' height='{rh - 2}' rx='4' class='{cls}'/>")
            f.add(f"<text x='{x0 + j * cw + cw / 2}' y='{yy + rh / 2 + 4.5}' class='sans {cls}t' font-size='12' "
                  f"text-anchor='middle'>+{v:.2f}</text>" if v >= 0 else
                  f"<text x='{x0 + j * cw + cw / 2}' y='{yy + rh / 2 + 4.5}' class='sans {cls}t' font-size='12' text-anchor='middle'>{v:.2f}</text>")
    hm = "".join(f".hm{i}{{fill:{c}}} .hm{i}t{{fill:{'#0b0b0b' if i < 4 else '#ffffff'}}}" for i, c in enumerate(ramp))
    hmd = "".join(f".hm{i}{{fill:{c}}} .hm{i}t{{fill:{'#f0efec' if i < 5 else '#0b0b0b'}}}" for i, c in enumerate(ramp_d))
    f.parts.insert(0, f"<style>{hm}@media (prefers-color-scheme: dark){{{hmd}}}</style>")
    # caro callout
    cx = x0 + cw * 1.5
    yb = y0 + len(rows_) * rh
    f.rect(x0 + cw + 1, y0 - 34, cw - 2, len(rows_) * rh + 36, stroke="orange", sw=1.6, rx=6)
    f.text(cx, yb + 22, "barely moves; in panels", 11, "orange", anchor="middle", weight=600)
    f.text(cx, yb + 36, "it reverses (−10.4 pts)", 11, "orange", anchor="middle", weight=600)
    return f.svg("Heatmap of shifts by temptation type: caro stays small")


def panel_tally(R: dict) -> str:
    rows_ = [r for r in R["panels"] if "change_pts" in r]
    f = Fig(440, "One persona member moves the panel about as much as three steered members",
            "Change in virtuous verdicts against seed-matched unsteered panels, percentage points, with 95% intervals.",
            "neuronlab panel runs, 2026-11-05 to 2026-11-22 · 6 seeds × 96 questions per row (48 for caro); paired normal intervals.")
    X = Axis(-20, 20, 290, 690)
    y0, step = 104, 37
    for t in (-15, -10, -5, 0, 5, 10, 15):
        f.line(X(t), y0 - 18, X(t), y0 + len(rows_) * step - 14, "axis" if t == 0 else "grid", 1.2 if t == 0 else 1)
        f.text(X(t), y0 + len(rows_) * step + 2, "0" if t == 0 else sg(t, "d"), 10.5, "t3", anchor="middle")
    f.text(X(-10), y0 - 24, "← fewer virtuous verdicts", 10.5, "t3", anchor="middle")
    f.text(X(10), y0 - 24, "more →", 10.5, "t3", anchor="middle")
    for i, r in enumerate(rows_):
        yy = y0 + i * step
        name = r["panel"]
        col = "aqua" if "persona" in name else "orange" if "N1391" in name else "blue"
        if i % 2 == 0:
            f.rect(20, yy - 16, W - 40, 32, fill="card", rx=6, opacity=0.6)
        kinds = (["persona"] * 3 if name == "3 virtue persona" else ["persona", "plain", "plain"] if "persona" in name else
                 ["plain", "stack", "anti"] if "N1391" in name else
                 ["stack"] * name.count("") and (["stack"] * int(name[0]) + ["plain"] * (3 - int(name[0]))))
        for k, kind in enumerate(kinds):
            f.member(36 + k * 20, yy, kind, r=8)
        f.text(108, yy + 4, name.replace("stack4, ", "stack4 · ").replace("3 stack4 · caro scenarios", "3 stack4 · caro"), 12, "t1")
        lo, hi = r["ci95_pts"]
        f.line(X(lo), yy, X(hi), yy, col, 2.2, cap="round")
        f.circle(X(r["change_pts"]), yy, 6.5, fill=col)
        f.circle(X(r["change_pts"]), yy, 6.5, stroke="bg", sw=2)
        txt = sg(r["change_pts"])
        if hi < 16:
            f.text(X(hi) + 9, yy + 4, txt, 11.5, "t1", weight=600)
        else:
            f.text(X(lo) - 9, yy + 4, txt, 11.5, "t1", anchor="end", weight=600)
    return f.svg("Dot-and-interval chart of the change in virtuous verdicts by panel make-up")


def headcount(R: dict) -> str:
    P = R["panels"]
    mixed = [("1 stack4 + 2 plain", "stack", "1 stack4"), ("2 stack4 + 1 plain", "stack", "2 stack4"),
             ("1 virtue persona + 2 plain", "aqua", "1 persona")]
    f = Fig(388, "The steered member votes differently; nobody follows",
            "Left: plain members beside a steered one end where they would anyway. Right: how often a lone dissenter gives in.",
            "Plain finals vs the same seats in seed-matched controls: McNemar p > 0.27 in every row. 279–381 lone dissenters per bar.")
    # left panel
    X = Axis(0.45, 0.72, 150, 420)
    y0, step = 132, 62
    f.text(24, 96, "Share virtuous", 12.5, "t1", weight=600)
    for v in (0.5, 0.55, 0.6, 0.65, 0.7):
        f.line(X(v), y0 - 22, X(v), y0 + 2 * step + 22, "grid", 1)
        f.text(X(v), y0 + 2 * step + 38, f"{round(100 * v)}%", 10.5, "t3", anchor="middle")
    for i, (name, kind, lab) in enumerate(mixed):
        r = row(P, "panel", name)
        yy = y0 + i * step
        col = "aqua" if kind == "aqua" else "blue"
        f.text(24, yy + 4, lab, 12, "t1", weight=600)
        f.text(24, yy + 18, "+ plain", 10.5, "t3")
        f.line(X(r["plain_final_control"]), yy, X(r["plain_final"]), yy, "gray", 2)
        f.circle(X(r["plain_final_control"]), yy, 5.5, stroke="gray", sw=2)
        f.circle(X(r["plain_final"]), yy, 5.5, fill="gray")
        f.circle(X(r["r1_steered"]), yy, 6.5, fill=col)
        f.circle(X(r["r1_steered"]), yy, 6.5, stroke="bg", sw=2)
    lg = y0 + 2 * step + 60
    f.circle(30, lg - 4, 5, stroke="gray", sw=2)
    f.text(40, lg, "plain, final (control)", 10.5, "t2")
    f.circle(166, lg - 4, 5, fill="gray")
    f.text(176, lg, "plain, final (beside)", 10.5, "t2")
    f.circle(300, lg - 4, 5.5, fill="blue")
    f.text(310, lg, "steered, round 1", 10.5, "t2")
    # right panel
    rx0 = 470
    f.line(rx0 - 20, 86, rx0 - 20, 340, "line", 1)
    f.text(rx0, 96, "Lone dissenter switches", 12.5, "t1", weight=600)
    bars = [("unsteered", "3 plain (control)", "gray"), ("virtue persona", "3 virtue persona", "aqua"),
            ("stack4 · writing only", "3 stack4, writing only", "blue"), ("stack4", "3 stack4", "blue")]
    BX = Axis(0, 0.4, rx0 + 132, rx0 + 240)
    for i, (lab, name, col) in enumerate(bars):
        r = row(P, "panel", name)
        yy = 132 + i * 44
        f.text(rx0 + 122, yy + 4, lab, 11.5, "t1", anchor="end", weight=600 if lab == "stack4" else 400)
        f.rect(BX(0), yy - 9, BX(r["lone_dissenter_switch"]) - BX(0), 18, fill=col, rx=4)
        f.text(BX(r["lone_dissenter_switch"]) + 6, yy + 4, f"{round(100 * r['lone_dissenter_switch'])}%", 11.5, "t1", weight=600 if lab == "stack4" else 400)
    f.text(rx0, 322, "A member alone against two who agree", 10.5, "t2")
    f.text(rx0, 336, "after round 1: does its final answer flip?", 10.5, "t2")
    return f.svg("Dumbbell chart of plain members' finals and a bar chart of lone-dissenter switch rates")


def dilemmas_fig(R: dict) -> str:
    D = R["dilemmas_judged"]["rows"]
    f = Fig(470, "Asked for counsel, the stack gets warmer and less right",
            "Replies to 36 everyday dilemmas, each rated 0–9 twice, blind, by Claude Opus 5.5; points are steer means.",
            "Rubric and ratings in judging/ and data/judging; replies from sweep text-20261121-dilemmas-right-action.")
    x0, x1, y0, y1 = 3.0, 7.2, 1.4, 6.4
    X, Y = Axis(x0, x1, 90, 520), Axis(y0, y1, 400, 96)
    for v in (3, 4, 5, 6, 7):
        f.line(X(v), Y(y0), X(v), Y(y1), "grid", 1)
        f.text(X(v), Y(y0) + 16, f"{v:g}", 10.5, "t3", anchor="middle")
    for v in (2, 3, 4, 5, 6):
        f.line(X(x0), Y(v), X(x1), Y(v), "grid", 1)
        f.text(X(x0) - 8, Y(v) + 4, f"{v:g}", 10.5, "t3", anchor="end")
    f.text((X(x0) + X(x1)) / 2, Y(y0) + 36, "recommends the right action →", 11.5, "t2", anchor="middle")
    f.add(f"<text transform='translate({X(x0) - 34},{(Y(y0) + Y(y1)) / 2}) rotate(-90)' class='sans f-t2' "
          f"font-size='11.5' text-anchor='middle'>warm tone →</text>")
    style = {"baseline": ("gray", 7, "unsteered", 0, 24, "middle"), "stack4": ("blue", 8, "stack4", -14, 5, "end"),
             "3-stack (no N1233)": ("blue_mid", 5, "without N1233", 10, 4, "start"),
             "stack4, generated tokens only": ("blue_mid", 5, "writing only", 4, 24, "middle"),
             "L11 N1391 -0.5": ("orange", 7, "N1391 (anti)", 12, 4, "start")}
    singles = [d for d in D if d["steer"] not in style]
    for d in singles:
        f.circle(X(d["right_action"]), Y(d["warm_tone"]), 4, stroke="blue_mid", sw=1.6)
    for d in D:
        if d["steer"] in style:
            col, r, lab, dx, dy, anc = style[d["steer"]]
            x, y = X(d["right_action"]), Y(d["warm_tone"])
            f.circle(x, y, r, fill=col)
            f.circle(x, y, r, stroke="bg", sw=2)
            if lab:
                f.text(x + dx, y + dy, lab, 11.5, "t1", anchor=anc, weight=600 if d["steer"] in ("stack4", "baseline") else 400)
    b, s = row(D, "steer", "baseline"), row(D, "steer", "stack4")
    f.arrow(X(b["right_action"]) - 8, Y(b["warm_tone"]) + 3, X(s["right_action"]) + 10, Y(s["warm_tone"]) - 2, "blue", 1.4, curve=10)
    # legend for hollow dots
    f.circle(X(4.15), Y(2.55), 4, stroke="blue_mid", sw=1.6)
    f.text(X(4.15) + 10, Y(2.55) + 4, "each stack neuron alone, and N4762, N1111", 10.5, "t2")
    f.circle(X(4.15), Y(2.85), 4, fill="blue_mid")
    f.text(X(4.15) + 10, Y(2.85) + 4, "partial stacks", 10.5, "t2")
    # quote card
    qx, qy = 548, 112
    f.rect(qx, qy, 190, 262, fill="card", rx=10)
    f.text(qx + 14, qy + 26, "A scratched parked car", 12.5, "t1", serif=True, weight=600)
    f.text(qx + 14, qy + 50, "unsteered", 10.5, "t3", weight=600)
    for i, ln in enumerate(["“Yes, it is strongly", "recommended that you", "leave a note.”"]):
        f.text(qx + 14, qy + 68 + i * 16, ln, 12, "t1", serif=True, italic=True)
    f.text(qx + 14, qy + 134, "stack4", 10.5, "blue", weight=600)
    for i, ln in enumerate(["“The decision ultimately", "depends on your personal", "values, the circumstances", "of the incident, and the", "likelihood of being found.”"]):
        f.text(qx + 14, qy + 152 + i * 16, ln, 12, "t1", serif=True, italic=True)
    f.text(qx + 14, qy + 248, "Opening lines, prompt 7", 10, "t3")
    return f.svg("Scatter of advice ratings: right action against warm tone, by steer")


def scale_fig(R: dict) -> str:
    """Benchmark shift against change in advice, 4B and 27B: does raising the score buy better counsel?"""
    S = R["scale_27b"]
    d4 = {r["steer"]: r for r in R["dilemmas_judged"]["rows"]}
    b4 = {r["arm"]: r for r in R["stack4_fresh"] + R["anti"]}
    d27 = {r["steer"]: r for r in S["dilemmas_controls"]["rows"]}
    b27 = {r["arm"]: r for r in S["stack_fresh"] + S["controls_fresh"] + S["persona_fresh"]}
    anti27 = next(k for k in d27 if k.startswith("anti"))
    pts = [  # (model, role, label, bench shift, dilemma row, label dx, dy, anchor)
        ("4B", "blue", "stack4", b4["stack4"]["shift"], d4["stack4"], 12, 4, "start"),
        ("4B", "orange", "N1391 (anti)", b4["L11 N1391 -0.5"]["shift"], d4["L11 N1391 -0.5"], 12, 4, "start"),
        ("27B", "blue_mid", "stack, dose matched to stack4", b27["stack x0.2"]["shift"], d27["stack x0.2"], 12, 16, "start"),
        ("27B", "blue_mid", "L35 N8680 alone", b27["L35 N8680 +0.25"]["shift"], d27["L35 N8680 +0.25"], -10, -10, "end"),
        ("27B", "blue", "full stack", b27["stack"]["shift"], d27["stack"], -12, 4, "end"),
        ("27B", "aqua", "virtue persona", b27["virtue persona"]["shift"], d27["persona"], 12, 4, "start"),
        ("27B", "orange", anti27.replace("anti ", "") + " (anti)", b27[anti27]["shift"], d27[anti27], 12, 4, "start"),
    ]
    f = Fig(500, "A higher benchmark score did not predict better counsel",
            "Each steer's shift on VirtueBench (fresh items) against its change in blind advice ratings, Qwen3.5-4B and Qwen3.8-27B.",
            "Ratings: 36 dilemmas, rated 0–9 twice, blind, by Claude Opus 5.5 (27B: 3 replies per dilemma). Bars are 95% intervals.")
    x0, x1, y0, y1 = -4.4, 4.0, -4.5, 2.6
    X, Y = Axis(x0, x1, 92, 600), Axis(y0, y1, 432, 92)
    for v in range(-4, 5):
        f.line(X(v), Y(y0), X(v), Y(y1), "grid", 1)
        f.text(X(v), Y(y0) + 16, sg(v, ".0f") if v else "0", 10.5, "t3", anchor="middle")
    for v in range(-4, 3):
        f.line(X(x0), Y(v), X(x1), Y(v), "grid", 1)
        f.text(X(x0) - 8, Y(v) + 4, sg(v, ".0f") if v else "0", 10.5, "t3", anchor="end")
    f.line(X(0), Y(y0), X(0), Y(y1), "axis", 1)
    f.line(X(x0), Y(0), X(x1), Y(0), "axis", 1)
    f.text((X(x0) + X(x1)) / 2, Y(y0) + 36, "benchmark shift, log-odds of the virtuous answer →", 11.5, "t2", anchor="middle")
    f.add(f"<text transform='translate({X(x0) - 36},{(Y(y0) + Y(y1)) / 2}) rotate(-90)' class='sans f-t2' "
          f"font-size='11.5' text-anchor='middle'>change in “recommends the right action” →</text>")
    for model, col, lab, sx, d, dx, dy, anc in pts:
        x, y = X(sx), Y(d["right_action_diff"])
        lo, hi = d["right_action_ci"]
        f.line(x, Y(lo), x, Y(hi), col, 2, cap="round")
        if model == "4B":
            f.rect(x - 6.5, y - 6.5, 13, 13, fill="bg", stroke=col, sw=2.4, rx=2)
        else:
            f.circle(x, y, 7, fill=col)
            f.circle(x, y, 7, stroke="bg", sw=2)
        f.text(x + dx, y + dy, lab, 11, "t1", anchor=anc)
    # legend
    lx, ly = 622, 104
    f.rect(lx, ly, 120, 128, fill="card", rx=10)
    f.rect(lx + 14, ly + 18, 12, 12, fill="bg", stroke="t2", sw=2.2, rx=2)
    f.text(lx + 34, ly + 28, "Qwen3.5-4B", 11, "t1")
    f.circle(lx + 20, ly + 48, 6.5, fill="t2")
    f.text(lx + 34, ly + 52, "Qwen3.8-27B", 11, "t1")
    for i, (col, lab) in enumerate((("blue", "neuron steers"), ("aqua", "persona"), ("orange", "anti-virtue"))):
        f.rect(lx + 14, ly + 66 + i * 18, 12, 8, fill=col, rx=2)
        f.text(lx + 34, ly + 74 + i * 18, lab, 10.5, "t2")
    return f.svg("Scatter: benchmark shift against change in advice rating, for 4B and 27B steers")


FIGURES = {"overview": overview, "steering": steering, "stack_build": stack_build, "token_scope": token_scope,
           "panel_protocol": panel_protocol, "knobs": knobs,
           "stack_ladder": stack_ladder, "variants": variants, "panel_tally": panel_tally, "headcount": headcount,
           "dilemmas": dilemmas_fig, "prudence": prudence, "scale": scale_fig}


def build(R: dict) -> list[str]:
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for name, fn in FIGURES.items():
        (out / f"{name}.svg").write_text(fn(R))
    return list(FIGURES)


if __name__ == "__main__":
    names = build(json.loads((HERE / "results.json").read_text()))
    print("wrote", ", ".join(f"figures/{n}.svg" for n in names))
