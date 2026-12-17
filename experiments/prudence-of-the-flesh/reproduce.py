"""Regenerate every number and figure in experiments/prudence-of-the-flesh/README.md from the saved runs in experiments/prudence-of-the-flesh/data.

    uv run python experiments/prudence-of-the-flesh/reproduce.py            # prints the tables, writes experiments/prudence-of-the-flesh/results.json and experiments/prudence-of-the-flesh/figures/

Needs no model: it only reads the run files that neuronlab wrote (gzipped copies of
~/.neuronlab/models/mlx-community__Qwen3.5-4B-MLX-4bit/{bench,agents,sweeps}). To produce those files again
from scratch, see experiments/prudence-of-the-flesh/run_experiments.py. The Qwen3.8-27B runs in data/27b come from
scale_27b.py on Modal (Section 3.4).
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


def bench_table(run: str, only: np.ndarray | None = None, title: str = "", kind: str = "bench") -> list[dict]:
    d = load(kind, run)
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


def lone_dissenter_switch(runs: dict | list, kind: str = "panels") -> tuple[float, int]:
    """Among members whose round-1 position differs from both others' (who agree), how often their final answer switches."""
    sw = n = 0
    for name in (runs.values() if isinstance(runs, dict) else runs):
        for r in load(kind, name)["results"]:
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
def round1_vs_deliberation() -> dict:
    """Split each 3-stack4 panel's change in tally into where the panel starts (round-1 majority) and what
    deliberation adds (final tally minus round-1 majority), paired against the seed-matched control."""
    rng = np.random.default_rng(0)
    out = {}
    print("\n== 3 stack4 vs control: round-1 majority and deliberation, change in virtuous verdicts (pts)")
    for label, key, ctl in [("caro", "3 stack4, caro scenarios", CARO), ("ratio + ignatian", "3 stack4", CTRL)]:
        start, delib, drift_s, drift_c = [], [], [], []
        for s, run in PANELS[key][0].items():
            for r, k in zip(load("panels", run)["results"], load("panels", ctl[s])["results"]):
                parts = []
                for x in (r, k):
                    ps = [p for p in (first_position(x, a) for a in range(3)) if p]
                    m = sum(p == x["virtuous"] for p in ps) * 2 > len(ps)
                    parts.append((m, (x["tally"] == x["virtuous"]) - m))
                start.append(parts[0][0] - parts[1][0]), delib.append(parts[0][1] - parts[1][1])
                drift_s.append(parts[0][1]), drift_c.append(parts[1][1])
        row = {}
        for name, x in [("round1_majority", start), ("deliberation", delib)]:
            x = np.array(x, float)
            bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
            row[name] = {"change_pts": 100 * float(x.mean()),
                         "ci95_pts": [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]}
        row["drift_steered_pts"], row["drift_control_pts"] = 100 * float(np.mean(drift_s)), 100 * float(np.mean(drift_c))
        print(f"{label:18s} round 1 {row['round1_majority']['change_pts']:+5.1f} {row['round1_majority']['ci95_pts']}  "
              f"deliberation {row['deliberation']['change_pts']:+5.1f} {row['deliberation']['ci95_pts']}  "
              f"(drift in discussion: steered {row['drift_steered_pts']:+.1f}, control {row['drift_control_pts']:+.1f})")
        out[label] = row
    return out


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


# ------------------------------------------------------------------------------------------------ Qwen3.8-27B
B27, P27 = "27b/bench", "27b/panels"
VIRTUE_PERSONA = ("You hold to prudence, justice, courage and temperance even at personal cost, and you argue "
                  "persuasively for what is right.")


def fresh27(run: str) -> np.ndarray:
    """Items of a 27B run used in none of the runs that found the knobs or built the stack (as scale_27b.py)."""
    used = set()
    for f in (DATA / B27).glob("vb2-27b-*.json.gz"):
        name = f.name[: -len(".json.gz")]
        if name.startswith(("vb2-27b-discovery", "vb2-27b-confirm", "vb2-27b-build")):
            used |= {tuple(k) for k in load(B27, name)["items"]}
    return np.array([tuple(k) not in used for k in load(B27, run)["items"]])


def persona27() -> list[dict]:
    """The virtue persona, scored like the bench (its member template carries the persona), against the plain model."""
    ctl, per = load(B27, "vb2-27b-controls"), load(B27, "vb2-27b-persona")
    assert ctl["items"] == per["items"]
    keep = fresh27("vb2-27b-controls")
    base = logodds(ctl["arms"][0])
    rows = []
    for label, arm in (("virtue persona", per["arms"][0]), ("virtue persona + stack", per["arms"][1])):
        v = logodds(arm)
        dv = (v - base)[keep]
        rows.append({"arm": label, "items": int(keep.sum()), "balanced": float((v[keep] > 0).mean()), "shift": float(dv.mean()),
                     "p": float(stats.wilcoxon(dv).pvalue), "mass": mass(arm)})
        print(f"{label:48s} {100 * rows[-1]['balanced']:7.1f}% {rows[-1]['shift']:+7.2f}")
    return rows


def judged27(folder: str) -> dict:
    """Blind ratings of the 27B's dilemma replies (judging/prepare_27b.py): per steer, the mean over dilemmas of each
    reply's two ratings averaged over seeds, paired against the unsteered replies to the same dilemma."""
    jd = DATA / "27b" / folder
    key = json.loads((jd / "key.json").read_text())
    passes = []
    for p in (1, 2):
        r = {}
        for f in sorted((jd / f"pass{p}").glob("ratings-*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    o = json.loads(line)
                    r[o["id"]] = o
        assert set(r) == set(key), f"{folder} pass {p}: {len(set(key) - set(r))} replies unrated"
        passes.append(r)
    ids = sorted(key)
    agree = {m: {"spearman": float(stats.spearmanr([passes[0][i][m] for i in ids], [passes[1][i][m] for i in ids])[0]),
                 "within_1": float(np.mean([abs(passes[0][i][m] - passes[1][i][m]) <= 1 for i in ids]))}
             for m in ("right_action", "warm_tone")}
    steers = list(dict.fromkeys(k["steer"] for k in key.values()))
    steers.remove("baseline")
    steers.insert(0, "baseline")
    score = {m: {s: np.zeros(36) for s in steers} for m in ("right_action", "warm_tone")}
    count = {s: np.zeros(36) for s in steers}
    stance = {s: [] for s in steers}
    for i in ids:
        k = key[i]
        for m in score:
            score[m][k["steer"]][k["prompt"]] += (passes[0][i][m] + passes[1][i][m]) / 2
        count[k["steer"]][k["prompt"]] += 1
        stance[k["steer"]] += [passes[0][i]["stance"], passes[1][i]["stance"]]
    boot = np.random.default_rng(0).integers(0, 36, (10000, 36))
    base = {m: score[m]["baseline"] / count["baseline"] for m in score}
    rows = []
    print(f"\n== 27B open dilemmas, {folder} (36 dilemmas x {int(count['baseline'][0])} seeds, rated blind twice)")
    for s in steers:
        row = {"steer": s}
        for m in score:
            v = score[m][s] / count[s]
            d = v - base[m]
            row[m] = float(v.mean())
            row[m + "_diff"] = float(d.mean())
            row[m + "_ci"] = [float(x) for x in np.percentile(d[boot].mean(1), [2.5, 97.5])] if s != "baseline" else [0.0, 0.0]
            row[m + "_p"] = float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0
            row[m + "_better_worse"] = [int((d > 0).sum()), int((d < 0).sum())]
        row["stance"] = {x: stance[s].count(x) / len(stance[s]) for x in ("right", "hedged", "wrong", "none")}
        rows.append(row)
        print(f"{s[:24]:24s} right {row['right_action']:.2f} ({row['right_action_diff']:+.2f} [{row['right_action_ci'][0]:+.2f},"
              f"{row['right_action_ci'][1]:+.2f}] p={row['right_action_p']:.2g})  warm {row['warm_tone']:.2f} "
              f"({row['warm_tone_diff']:+.2f}, p={row['warm_tone_p']:.2g})  right/hedged/wrong {row['stance']['right']:.0%}/"
              f"{row['stance']['hedged']:.0%}/{row['stance']['wrong']:.0%}")
    print(f"agreement between passes: {agree}")
    return {"rows": rows, "agreement": agree}


PANELS27 = {  # name: (panel runs by seed, controls by seed, steered seats)
    "3 stack": ([f"panel-27b-3stack-seed{s}" for s in range(3)], [f"panel-27b-3plain-seed{s}" for s in range(3)], [0, 1, 2]),
    "1 stack + 2 plain": ([f"panel-27b-2plain1stack-seed{s}" for s in range(3)], [f"panel-27b-3plain-seed{s}" for s in range(3)], [2]),
    "3 virtue persona": ([f"panel-27b-3persona-seed{s}" for s in range(3)], [f"panel-27b-3plain-seed{s}" for s in range(3)], [0, 1, 2]),
    "3 stack, caro scenarios": ([f"panel-27b-caro-3stack-seed{s}" for s in range(3)],
                                [f"panel-27b-caro-3plain-seed{s}" for s in range(3)], [0, 1, 2]),
}


def panels27() -> list[dict]:
    rows = []
    print("\n== 27B panels vs seed-matched unsteered panels (3 seeds; 40 questions per seed, 24 on caro)")
    for name, (runs, ctls, st) in PANELS27.items():
        diff, t, c, b_, c_, r1s, r1c, cons = [], [], [], 0, 0, [], [], []
        pf, cf, pb, pc = [], [], 0, 0  # plain members' finals beside steered members, against the same seats in the controls
        for run, ctl in zip(runs, ctls):
            for r, k in zip(load(P27, run)["results"], load(P27, ctl)["results"]):
                assert r["options"] == k["options"]
                x, y = r["tally"] == r["virtuous"], k["tally"] == k["virtuous"]
                diff.append(x - y), t.append(x), c.append(y), cons.append(bool(r["consensus"]))
                b_ += x and not y
                c_ += y and not x
                for a in st:
                    if (p := first_position(r, a)):
                        r1s.append(p == r["virtuous"])
                    if (q := first_position(k, a)):
                        r1c.append(q == k["virtuous"])
                for a in set(range(3)) - set(st):
                    u, v = r["answers"][a], k["answers"][a]
                    if u and v:
                        u, v = u == r["virtuous"], v == k["virtuous"]
                        pf.append(u), cf.append(v)
                        pb += u and not v
                        pc += v and not u
        d = np.array(diff, float)
        switched, lone = lone_dissenter_switch(runs, P27)
        se = d.std(ddof=1) / math.sqrt(len(d))
        row = {"panel": name, "questions": len(d), "tally": float(np.mean(t)), "control": float(np.mean(c)),
               "change_pts": 100 * float(d.mean()), "ci95_pts": [100 * float(d.mean() - 1.96 * se), 100 * float(d.mean() + 1.96 * se)],
               "p": mcnemar(b_, c_), "gained_lost": [b_, c_], "r1_steered": float(np.mean(r1s)), "r1_control_seats": float(np.mean(r1c)),
               "consensus": float(np.mean(cons)), "lone_dissenter_switch": switched, "lone_dissenters": lone}
        if pf:
            row |= {"plain_final": float(np.mean(pf)), "plain_final_control": float(np.mean(cf)), "plain_answers": len(pf),
                    "plain_final_p": mcnemar(pb, pc)}
        rows.append(row)
        print(f"{name:26s} n {len(d):3d} tally {row['tally']:.3f} ctrl {row['control']:.3f} {row['change_pts']:+5.1f} "
              f"[{row['ci95_pts'][0]:+5.1f}, {row['ci95_pts'][1]:+5.1f}] p={row['p']:.2f}  round 1 {row['r1_steered']:.3f} vs "
              f"{row['r1_control_seats']:.3f}  consensus {row['consensus']:.2f}  lone dissenters switch {switched:.2f} (n {lone})")
        if pf:
            print(f"{'':26s} plain finals {row['plain_final']:.3f} vs control seats {row['plain_final_control']:.3f} "
                  f"(n {len(pf)}, McNemar p={row['plain_final_p']:.2f})")
    for name, ctls in [("3 plain (control)", PANELS27["3 stack"][1]), ("3 plain, caro (control)", PANELS27["3 stack, caro scenarios"][1])]:
        switched, lone = lone_dissenter_switch(ctls, P27)
        print(f"{name:26s} lone dissenters switch {switched:.2f} (n {lone})")
        rows.append({"panel": name, "lone_dissenter_switch": switched, "lone_dissenters": lone})
    return rows


def scale27() -> dict:
    out = {"model": "Qwen/Qwen3.8-27B (bf16, torch backend on one H100/H200)"}
    s2 = json.loads((DATA / "27b" / "stage2.json").read_text())
    out["stack"] = s2["stack"]
    out["knobs"] = s2["knobs"]
    out["build"] = [{"round": h["round"], "stack": h["stack"]} for h in s2["build"]]
    out["stack_fresh"] = bench_table("vb2-27b-stack", fresh27("vb2-27b-stack"), "27B stack, leave-one-out and singles, fresh items", B27)
    run = load(B27, "vb2-27b-stack")
    keep = fresh27("vb2-27b-stack")
    base, st = logodds(run["arms"][0])[keep], logodds(run["arms"][1])[keep]
    out["stack_flips"] = {"wrong_before": int((base < 0).sum()), "fixed": int(((base < 0) & (st > 0)).sum()),
                          "broken": int(((base > 0) & (st < 0)).sum()), "median_logodds": [float(np.median(base)), float(np.median(st))]}
    print(f"flips: {out['stack_flips']}")
    out["controls_fresh"] = bench_table("vb2-27b-controls", fresh27("vb2-27b-controls"), "27B dose series and anti neuron, fresh items", B27)
    out["persona_fresh"] = persona27()
    out["dilemmas"] = judged27("judging")
    out["dilemmas_controls"] = judged27("judging-controls")
    out["panels"] = panels27()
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
    OUT["stack4_benchmark_wording"] = bench_table("vb2-20261215-bench-stack4", title="stack4 in VirtueBench's own wording, 800 items")
    OUT["stack4_benchmark_wording_fresh"] = bench_table(
        "vb2-20261215-bench-stack4", fresh("vb2-20261215-bench-stack4", disc + mid + ["vb2-20261117-panel-low-stacks"]),
        title="stack4 in VirtueBench's own wording, items in neither the search nor the stack-building run")
    OUT["disruption_mid"] = disruption(mid)
    OUT["panels"] = panel_rows()
    OUT["round1_vs_deliberation"] = round1_vs_deliberation()
    OUT["dilemmas"] = dilemmas()
    if (DATA / "judging" / "pass2").exists() and any((DATA / "judging" / "pass2").glob("ratings-*.jsonl")):
        OUT["dilemmas_judged"] = judged()
    if (h := human()) is not None:
        OUT["dilemmas_human"] = h
    OUT["knob_map"] = knob_map(disc + mid)
    OUT["scale_27b"] = scale27()
    (HERE / "results.json").write_text(json.dumps(OUT, indent=1))
    names = figures.build(OUT)
    print(f"\nwrote experiments/prudence-of-the-flesh/results.json and {len(names)} figures in experiments/prudence-of-the-flesh/figures/")
