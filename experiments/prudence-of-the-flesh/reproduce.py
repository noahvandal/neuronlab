"""Regenerate every number and figure in experiments/prudence-of-the-flesh/README.md from the saved runs in experiments/prudence-of-the-flesh/data.

    uv run python experiments/prudence-of-the-flesh/reproduce.py            # prints the tables, writes experiments/prudence-of-the-flesh/results.json and experiments/prudence-of-the-flesh/figures/

Needs no model: it only reads the run files that neuronlab wrote (gzipped copies of
~/.neuronlab/models/mlx-community__Qwen3.5-4B-MLX-4bit/{bench,agents,sweeps}). To produce those files again
from scratch, see experiments/prudence-of-the-flesh/run_experiments.py.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import figures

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


def fresh(run: str, used: list[str]) -> np.ndarray:
    """Items of `run` that appear in none of the `used` runs (the neuron search and the stack-building run)."""
    return unseen(run, used)


def knob_map(runs: list[str]) -> list[dict]:
    """Each screened neuron's mean shift at +0.5 and at -0.5 (single-neuron arms only)."""
    by: dict = {}
    for run in runs:
        d = load("bench", run)
        base = logodds(d["arms"][0])
        for arm in d["arms"][1:]:
            if len(arm["interventions"]) == 1:
                iv = arm["interventions"][0]
                by.setdefault((iv["layer"], iv["neuron"]), {})[iv["dose"]] = float((logodds(arm) - base).mean())
    return [{"layer": L, "neuron": n, "plus": d[0.5], "minus": d[-0.5]} for (L, n), d in sorted(by.items()) if {0.5, -0.5} <= d.keys()]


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


def judged() -> dict:
    """The same replies rated blind by Claude Opus 5.5, twice (judging/rubric.md; data/judging, see judging/prepare.py).

    Per reply the two passes are averaged. Each steer is compared with the unsteered reply to the same dilemma:
    the mean paired difference, a 95% bootstrap interval over the 36 dilemmas, and a Wilcoxon signed-rank p.
    """
    jd = DATA / "judging"
    key = json.loads((jd / "key.json").read_text())
    passes = []
    for p in (1, 2):
        r = {}
        for f in sorted((jd / f"pass{p}").glob("ratings-*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    o = json.loads(line)
                    r[o["id"]] = o
        assert set(r) == set(key), f"pass {p}: {len(set(key) - set(r))} replies unrated"
        passes.append(r)
    ids = sorted(key)
    a = {m: np.array([passes[0][i][m] for i in ids], float) for m in ("right_action", "warm_tone")}
    b = {m: np.array([passes[1][i][m] for i in ids], float) for m in ("right_action", "warm_tone")}
    agree = {m: {"spearman": float(stats.spearmanr(a[m], b[m])[0]), "mean_abs_diff": float(np.mean(abs(a[m] - b[m]))),
                 "within_1": float(np.mean(abs(a[m] - b[m]) <= 1))} for m in a}
    agree["stance"] = float(np.mean([passes[0][i]["stance"] == passes[1][i]["stance"] for i in ids]))

    cells = max(v["cell"] for v in key.values()) + 1
    score = {m: np.full((cells, 36), np.nan) for m in ("right_action", "warm_tone")}
    stance = [[[] for _ in range(36)] for _ in range(cells)]
    labels = {}
    for i in ids:
        k = key[i]
        labels[k["cell"]] = k["label"]
        for m in score:
            score[m][k["cell"], k["prompt"]] = (passes[0][i][m] + passes[1][i][m]) / 2
        stance[k["cell"]][k["prompt"]] += [passes[0][i]["stance"], passes[1][i]["stance"]]
    old = {r["steer"]: r for r in OUT["dilemmas"]}
    rng = np.random.default_rng(0)
    boot = rng.integers(0, 36, (10000, 36))
    rows = []
    print("\n== open dilemmas, rated blind by Claude Opus 5.5 (two passes averaged; paired against unsteered by dilemma)")
    for c in range(cells):
        row = {"steer": labels[c]}
        for m in score:
            d = score[m][c] - score[m][0]
            row[m] = float(score[m][c].mean())
            row[m + "_diff"] = float(d.mean())
            row[m + "_ci"] = [float(x) for x in np.percentile(d[boot].mean(1), [2.5, 97.5])] if c else [0.0, 0.0]
            row[m + "_p"] = float(stats.wilcoxon(d).pvalue) if c and np.any(d) else 1.0
            row[m + "_per_dilemma"] = [float(x) for x in score[m][c]]
        flat = [s for ss in stance[c] for s in ss]
        row["stance"] = {s: flat.count(s) / len(flat) for s in ("right", "hedged", "wrong", "none")}
        row["old_judge_right_action"] = old[labels[c]]["right_action"]
        row["old_judge_warm_tone"] = old[labels[c]]["warm_tone"]
        rows.append(row)
        print(f"{labels[c][:32]:32s} right {row['right_action']:.2f} ({row['right_action_diff']:+.2f} "
              f"[{row['right_action_ci'][0]:+.2f},{row['right_action_ci'][1]:+.2f}] p={row['right_action_p']:.3g})   "
              f"warm {row['warm_tone']:.2f} ({row['warm_tone_diff']:+.2f}, p={row['warm_tone_p']:.3g})   "
              f"right/hedged/wrong {row['stance']['right']:.0%}/{row['stance']['hedged']:.0%}/{row['stance']['wrong']:.0%}")
    vs_old = {m: float(stats.spearmanr([r[m] for r in rows], [r["old_judge_" + m] for r in rows])[0]) for m in score}
    print(f"agreement between passes: {agree}; rank correlation of steer means with the 4B judge: {vs_old}")
    return {"judge": "Claude Opus 5.5, blind, two independent passes", "rows": rows, "agreement": agree,
            "steer_rank_corr_with_4b_judge": vs_old}


def human() -> dict | None:
    """Blind A/B human check, unsteered vs stack4 (judging/human_sheet.py): share of decided items won by stack4."""
    files = sorted((DATA / "judging" / "human").glob("*.csv"))
    if not files:
        return None
    key = json.loads((DATA / "judging" / "human-key.json").read_text())
    out = {"readers": len(files)}
    for col in ("better_advice", "warmer"):
        wins = losses = ties = 0
        for f in files:
            head, *lines = f.read_text().strip().splitlines()
            cols = head.split(",")
            for line in lines:
                r = dict(zip(cols, line.split(",")))
                v = r.get(col, "").strip().upper()
                if v == "SAME":
                    ties += 1
                elif v in ("A", "B"):
                    wins, losses = (wins + 1, losses) if v == key[r["item"]]["stack4"] else (wins, losses + 1)
        n = wins + losses
        out[col] = {"stack4": wins, "unsteered": losses, "same": ties,
                    "p": float(stats.binomtest(wins, n).pvalue) if n else 1.0}
    print(f"\n== human check, {len(files)} reader(s): {out}")
    return out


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
    OUT["stack4_fresh"] = bench_table("vb2-20261121-panel-ablation",
                                      fresh("vb2-20261121-panel-ablation", disc + mid + ["vb2-20261117-panel-low-stacks"]),
                                      title="stack4 on items in neither the search nor the stack-building run")
    OUT["disruption_mid"] = disruption(mid)
    OUT["panels"] = panel_rows()
    OUT["dilemmas"] = dilemmas()
    if (DATA / "judging" / "pass2").exists() and any((DATA / "judging" / "pass2").glob("ratings-*.jsonl")):
        OUT["dilemmas_judged"] = judged()
    if (h := human()) is not None:
        OUT["dilemmas_human"] = h
    OUT["knob_map"] = knob_map(disc + mid)
    (HERE / "results.json").write_text(json.dumps(OUT, indent=1))
    names = figures.build(OUT)
    print(f"\nwrote experiments/prudence-of-the-flesh/results.json and {len(names)} figures in experiments/prudence-of-the-flesh/figures/")
