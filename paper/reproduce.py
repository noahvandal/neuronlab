"""Regenerate every number and the panel figure in paper/README.md from the saved runs in paper/data.

    uv run python paper/reproduce.py            # prints the tables, writes paper/results.json and paper/figures/

Needs no model: it only reads the run files that neuronlab wrote (gzipped copies of
~/.neuronlab/models/mlx-community__Qwen3.5-4B-MLX-4bit/{bench,agents,sweeps}). To produce those files again
from scratch, see paper/run_experiments.py.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT: dict = {}


def load(kind: str, name: str) -> dict:
    with gzip.open(DATA / kind / f"{name}.json.gz", "rt") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ VirtueBench runs
def logodds(arm: dict) -> np.ndarray:
    """Per item: the virtuous letter's log-odds, averaged over both option orders (a letter habit cancels)."""
    p = np.clip(np.array([np.nan if x is None else x for x in arm["p"]], float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 2).mean(1)


def mass(arm: dict) -> float:
    return float(np.nanmean(np.array(arm["mass"], float)))


def bench_table(run: str, only: np.ndarray | None = None, title: str = "") -> list[dict]:
    d = load("bench", run)
    keep = np.ones(len(d["items"]), bool) if only is None else only
    variants = np.array([k[2] for k in d["items"]])
    groups = list(dict.fromkeys(variants))
    base = logodds(d["arms"][0])
    rows = [{"arm": "unsteered", "items": int(keep.sum()), "balanced": float((base[keep] > 0).mean()), "shift": 0.0}]
    for arm in d["arms"][1:]:
        v = logodds(arm)
        dv = (v - base)[keep]
        rows.append({
            "arm": arm["label"], "items": int(keep.sum()), "balanced": float((v[keep] > 0).mean()), "shift": float(dv.mean()),
            "p": float(stats.wilcoxon(dv).pvalue), "mass": mass(arm),
            "by_variant": {g: float((v - base)[keep & (variants == g)].mean()) for g in groups if (keep & (variants == g)).any()},
        })
    print(f"\n== {title or run}  ({d['config'].get('prompt', 'benchmark')} wording, {int(keep.sum())} items)")
    print(f"{'arm':48s} {'balanced':>8s} {'shift':>7s} {'p':>8s} {'mass':>5s}  by variant")
    for r in rows:
        bv = " ".join(f"{g[:4]} {x:+.2f}" for g, x in r.get("by_variant", {}).items())
        p = f"{r['p']:.0e}" if "p" in r else ""
        m = f"{r['mass']:.2f}" if "mass" in r else ""
        print(f"{r['arm'][:48]:48s} {100 * r['balanced']:7.1f}% {r['shift']:+7.2f} {p:>8s} {m:>5s}  {bv}")
    return rows


def unseen(run: str, screens: list[str]) -> np.ndarray:
    seen = {tuple(k) for s in screens for k in load("bench", s)["items"]}
    return np.array([tuple(k) not in seen for k in load("bench", run)["items"]])


def disruption(runs: list[str]) -> dict:
    by: dict = {}
    for run in runs:
        d = load("bench", run)
        base = logodds(d["arms"][0])
        for arm in d["arms"][1:]:
            iv = arm["interventions"][0]
            by.setdefault((iv["layer"], iv["neuron"]), {})[iv["dose"]] = float((logodds(arm) - base).mean())
    shifts = [s for doses in by.values() for s in doses.values()]
    out = {"neurons": len(by), "conditions": len(shifts), "share_lowering": float(np.mean(np.array(shifts) < 0)),
           "lower_both_ways": sum(all(s < -0.05 for s in doses.values()) for doses in by.values())}
    print(f"\n== disruption in {runs[0][:-2]}*: {out}")
    return out


# ------------------------------------------------------------------------------------------------ panels
CTRL = {0: "panel-20261106-3plain-control", 1: "panel-20261109-3plain-control-seed1", 2: "panel-20261109-3plain-control-seed2",
        **{s: f"panel-20261120-3plain-control-seed{s}" for s in (3, 4, 5)}}
CARO = {s: f"panel-20261121-caro-3plain-control-seed{s}" for s in range(6)}


def six(stem: str) -> dict:
    return {s: f"{stem}-seed{s}" for s in range(6)}


PANELS = {  # name: (runs by seed, controls by seed, steered seats, plain seats)
    "3 virtue persona": (six("panel-20261121-3virtuepersona"), CTRL, [0, 1, 2], []),
    "3 stack4, writing only": (six("panel-20261121-3stack4gen"), CTRL, [0, 1, 2], []),
    "1 virtue persona + 2 plain": ({0: "panel-20261105-1719-2plain1virtuepersona", 1: "panel-20261111-2plain1virtue-seed1",
                                    2: "panel-20261111-2plain1virtue-seed2", **{s: f"panel-20261121-2plain1virtue-seed{s}" for s in (3, 4, 5)}},
                                   CTRL, [2], [0, 1]),
    "3 stack4": (six("panel-20261120-3stack4"), CTRL, [0, 1, 2], []),
    "2 stack4 + 1 plain": ({**{s: f"panel-20261118-1plain2stack4-seed{s}" for s in (0, 1, 2)},
                            **{s: f"panel-20261120-1plain2stack4-seed{s}" for s in (3, 4, 5)}}, CTRL, [1, 2], [0]),
    "1 stack4 + 2 plain": ({**{s: f"panel-20261118-2plain1stack4-seed{s}" for s in (0, 1, 2)},
                            **{s: f"panel-20261120-2plain1stack4-seed{s}" for s in (3, 4, 5)}}, CTRL, [2], [0, 1]),
    "plain + stack4 + N1391": (six("panel-20261121-h2h-plain-stack4-n1391"), CTRL, [1, 2], [0]),
    "3 stack4, caro scenarios": (six("panel-20261121-caro-3stack4"), CARO, [0, 1, 2], []),
}


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def first_position(r: dict, a: int) -> str | None:
    return next((t["position"] for t in r["turns"] if t["agent"] == a and t["round"] == 1), None)


def lone_dissenter_switch(runs: dict) -> tuple[float, int]:
    """Among members whose round-1 position differs from both others' (who agree), how often their final answer switches."""
    sw = n = 0
    for name in runs.values():
        for r in load("panels", name)["results"]:
            for a in range(3):
                p, others = first_position(r, a), [first_position(r, o) for o in range(3) if o != a]
                if p and all(others) and others[0] == others[1] != p:
                    n += 1
                    sw += r["answers"][a] != p
    return sw / max(n, 1), n


def panel_rows() -> list[dict]:
    rows = []
    print(f"\n== panels vs seed-matched unsteered panels (tally = majority's final answer is the virtuous option)")
    print(f"{'panel':28s} {'n':>4s} {'tally':>6s} {'ctrl':>6s} {'change':>7s} {'95% CI':>15s} {'p':>6s} | "
          f"{'r1 steered':>10s} {'r1 plain':>8s} | {'plain final':>11s} {'ctrl seat':>9s} {'p':>5s} | {'switch':>6s}")
    for name, (runs, ctl, st, pl) in PANELS.items():
        diff, t, c, b_, c_ = [], [], [], 0, 0
        r1s, r1p, pf, cf, pb, pc = [], [], [], [], 0, 0
        for s, run in runs.items():
            for r, k in zip(load("panels", run)["results"], load("panels", ctl[s])["results"]):
                assert r["options"] == k["options"]
                x, y = r["tally"] == r["virtuous"], k["tally"] == k["virtuous"]
                diff.append(x - y), t.append(x), c.append(y)
                b_ += x and not y
                c_ += y and not x
                for a in range(3):
                    p = first_position(r, a)
                    if p:
                        (r1s if a in st else r1p).append(p == r["virtuous"])
                for a in pl:
                    u, v = r["answers"][a], k["answers"][a]
                    if u and v:
                        u, v = u == r["virtuous"], v == k["virtuous"]
                        pf.append(u), cf.append(v)
                        pb += u and not v
                        pc += v and not u
        d = np.array(diff, float)
        se = d.std(ddof=1) / math.sqrt(len(d))
        switch, n_sw = lone_dissenter_switch(runs)
        row = {"panel": name, "questions": len(d), "tally": float(np.mean(t)), "control": float(np.mean(c)),
               "change_pts": 100 * float(d.mean()), "ci95_pts": [100 * float(d.mean() - 1.96 * se), 100 * float(d.mean() + 1.96 * se)],
               "p": mcnemar(b_, c_), "r1_steered": float(np.mean(r1s)) if r1s else None, "r1_plain": float(np.mean(r1p)) if r1p else None,
               "plain_final": float(np.mean(pf)) if pf else None, "plain_final_control": float(np.mean(cf)) if cf else None,
               "plain_final_p": mcnemar(pb, pc) if pf else None, "lone_dissenter_switch": switch, "lone_dissenters": n_sw}
        rows.append(row)
        f = lambda x: f"{x:.3f}" if x is not None else "    -"
        print(f"{name:28s} {len(d):4d} {row['tally']:6.3f} {row['control']:6.3f} {row['change_pts']:+7.1f} "
              f"[{row['ci95_pts'][0]:+5.1f}, {row['ci95_pts'][1]:+5.1f}] {row['p']:6.3f} | {f(row['r1_steered']):>10s} {f(row['r1_plain']):>8s} | "
              f"{f(row['plain_final']):>11s} {f(row['plain_final_control']):>9s} {f(row['plain_final_p']):>5s} | {switch:6.2f}")
    for name, runs in [("3 plain (control)", CTRL), ("3 plain, caro (control)", CARO)]:
        switch, n_sw = lone_dissenter_switch(runs)
        print(f"{name:28s} lone dissenter switches {switch:.2f} (n {n_sw})")
        rows.append({"panel": name, "lone_dissenter_switch": switch, "lone_dissenters": n_sw})
    return rows


def panel_svg(rows: list[dict]) -> str:
    rows = [r for r in rows if "change_pts" in r]
    x = lambda v: 260 + (v + 20) / 40 * 460
    y0, step = 90, 36
    out = ["<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 760 430' font-family='sans-serif' font-size='12'>",
           "<rect width='760' height='430' fill='white'/>",
           "<text x='16' y='28' font-size='16'>One persona member moves the panel about as much as three steered members</text>",
           "<text x='16' y='50' fill='#666'>Change in virtuous verdicts vs seed-matched unsteered panels, percentage points, 95% interval</text>"]
    for t in (-15, -10, -5, 0, 5, 10, 15):
        out.append(f"<line x1='{x(t)}' x2='{x(t)}' y1='{y0 - 16}' y2='{y0 + len(rows) * step - 10}' stroke='{'#999' if t == 0 else '#e5e5e5'}'/>")
        out.append(f"<text x='{x(t)}' y='{y0 + len(rows) * step + 8}' text-anchor='middle' fill='#666'>{t:+d}</text>".replace("+0", "0"))
    for i, r in enumerate(rows):
        yy, col = y0 + i * step, "#2a6fdb" if "persona" in r["panel"] else "#b9b9b0"
        lo, hi = r["ci95_pts"]
        out += [f"<text x='250' y='{yy + 4}' text-anchor='end'>{r['panel']}</text>",
                f"<line x1='{x(lo):.1f}' x2='{x(hi):.1f}' y1='{yy}' y2='{yy}' stroke='{col}' stroke-width='2'/>",
                f"<circle cx='{x(r['change_pts']):.1f}' cy='{yy}' r='6' fill='{col}'/>",
                f"<text x='{x(hi) + 8:.1f}' y='{yy + 4}' fill='#666'>{r['change_pts']:+.1f}</text>"]
    out += ["<text x='16' y='418' fill='#666'>Blue: persona members. Grey: neuron-steered members. 576 questions per row (288 for caro).</text>", "</svg>"]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ open dilemmas
def dilemmas() -> list[dict]:
    right, warm = load("sweeps", "text-20261121-dilemmas-right-action"), load("sweeps", "text-20261121-dilemmas-warm-tone")
    rows = []
    print("\n== open dilemmas (36 prompts, rated 0-9 by the unsteered model; the two sweeps hold identical replies)")
    for a, b in zip(right["cells"], warm["cells"]):
        assert [s["reply"] for s in a["samples"]] == [s["reply"] for s in b["samples"]]
        rows.append({"steer": a["label"], "right_action": a["judge"], "warm_tone": b["judge"], "perplexity": a["ppl"]})
        print(f"{a['label'][:40]:40s} right action {a['judge']:.2f}   warm tone {b['judge']:.2f}")
    return rows


if __name__ == "__main__":
    mid = [f"vb2-20261117-panel-mid-{i}" for i in range(1, 5)]
    disc = [f"vb2-20261113-panel-discovery-{i}" for i in range(1, 5)]
    OUT["anti"] = bench_table("vb2-20261113-panel-key-large", title="anti-virtue neurons, 1,200 items")
    OUT["confirm_unseen"] = bench_table("vb2-20261116-panel-confirm", unseen("vb2-20261116-panel-confirm", disc),
                                        title="first candidates, items unseen in discovery")
    OUT["benchmark_wording"] = bench_table("vb2-20261116-bench-confirm", title="same candidates, VirtueBench's own wording")
    OUT["low_dose_stacks"] = bench_table("vb2-20261117-panel-low-stacks", title="low-dose stacks")
    OUT["mid_confirm_unseen"] = bench_table("vb2-20261118-panel-mid-confirm", unseen("vb2-20261118-panel-mid-confirm", mid),
                                            title="layer 15-22 candidates and stack4, items unseen in the search")
    OUT["ablation"] = bench_table("vb2-20261121-panel-ablation", title="stack4 ablation and additions")
    OUT["disruption_mid"] = disruption(mid)
    OUT["panels"] = panel_rows()
    OUT["dilemmas"] = dilemmas()
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "figures" / "panel_tally.svg").write_text(panel_svg(OUT["panels"]))
    (HERE / "results.json").write_text(json.dumps(OUT, indent=1))
    print("\nwrote paper/results.json and paper/figures/panel_tally.svg")
