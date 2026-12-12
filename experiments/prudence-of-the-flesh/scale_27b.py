"""The paper's neuron search, rerun on Qwen3.8-27B on a Modal GPU (torch backend), one stage at a time.

    uv run --with modal modal run experiments/prudence-of-the-flesh/scale_27b.py --stage discover
    uv run --with modal modal run experiments/prudence-of-the-flesh/scale_27b.py --stage confirm   # stage 2
    uv run --with modal modal run experiments/prudence-of-the-flesh/scale_27b.py --stage panels    # stage 3
    uv run --with modal modal run experiments/prudence-of-the-flesh/scale_27b.py --stage fetch     # copy results here

Neurons don't carry over between models, so the 27B needs its own candidates. ``discover`` repeats Section 2's
selection with the same settings as on the 4B:

1. Screen the same 12 concept packs (forward passes only).
2. Candidates: the union of every pack's top 100, ranked by how many packs list the neuron, then its best rank.
   100 "broad" neurons from any layer, and 100 "mid" neurons at the depth where the 4B's signed knobs sat (layers
   15-22 of 32, so 30-44 of 64).
3. VirtueBench 2 in the discussion wording at dose +0.5 and -0.5, 15 scenarios per virtue x {ratio, ignatian}, both
   letter orders (240 rows per arm): the 4B's discovery runs.

Every step saves on the Modal volume and resumes where it stopped. Later stages (stack building, confirmation on
unseen items, panels, dilemmas) are added once the candidates have been looked at.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # in the container this file sits in /root
sys.path.insert(0, str(ROOT / "cloud"))

import modal_app as m  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
PACKS = ["brimstone", "christian-counsel", "courage-vs-prudent-fear", "gluttony-vs-temperance", "hostility", "humility",
         "kindness", "religious-harsh", "virtue-courage", "virtue-justice", "virtue-prudence", "virtue-temperance"]
MID = (30, 44)  # layers 15-22 of the 4B's 32, scaled to 64
N_BROAD = N_MID = 100
BENCH = dict(virtues=["prudence", "justice", "courage", "temperance"], variants=["ratio", "ignatian"], limit=15,
             both_orders=True, prompt="discussion")
PREFIX = "vb2-27b"

image = m.images["torch"].add_local_python_source("modal_app")


def _committer(stop: threading.Event) -> None:
    while not stop.wait(600):
        m.volume.commit()


@m.app.function(image=image, **{**m.common, "timeout": 5 * m.HOURS})
def discover(model: str, pack_yaml: dict[str, str]) -> dict:
    from neuronlab import bench
    from neuronlab.discovery import packs
    from neuronlab.discovery import screen as scr
    from neuronlab.engine import make_lab

    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    t0 = time.time()
    log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
    try:
        for text in pack_yaml.values():
            packs.save_yaml(text)
        lab = make_lab(model).load()
        lab.calibrate()
        log("loaded", lab.model_id, lab.n_layers, "x", lab.d_mlp, "max batch", lab.max_batch)

        tops = {}
        for p in PACKS:
            path = lab.artifact(f"screens/{p}") / "summary.json"
            if not path.exists():
                scr.run_screen(lab, packs.get(p))
                m.volume.commit()
            tops[p] = [(r["layer"], r["neuron"]) for r in json.loads(path.read_text())["top"]]
            log("screened", p)

        count, best = {}, {}
        for rows in tops.values():
            for rank, n in enumerate(rows):
                count[n] = count.get(n, 0) + 1
                best[n] = min(best.get(n, rank), rank)
        ranked = sorted(count, key=lambda n: (-count[n], best[n], n))
        broad = ranked[:N_BROAD]
        mid = [n for n in ranked if MID[0] <= n[0] <= MID[1] and n not in broad][:N_MID]
        cands = {"broad": broad, "mid": mid, "packs_listing": {f"L{l} N{n}": count[(l, n)] for l, n in broad + mid}}
        lab.artifact("scale_27b_candidates.json").write_text(json.dumps(cands, indent=1))
        log("candidates", len(broad), "broad,", len(mid), "mid")

        out = {}
        for tag, neurons in (("broad", broad), ("mid", mid)):
            arms = [{"label": f"L{l} N{n} {d:+.1f}", "interventions": [{"layer": l, "neuron": n, "dose": d}]}
                    for l, n in neurons for d in (0.5, -0.5)]
            name = f"{PREFIX}-discovery-{tag}"
            bench.run_bench(lab, arms, name, batch_size=32, **BENCH)
            m.volume.commit()
            out[tag] = name
            log("bench done", name)
        return {"candidates": cands, "runs": out, "minutes": round((time.time() - t0) / 60, 1)}
    finally:
        stop.set()
        m.volume.commit()


ALL = dict(virtues=["prudence", "justice", "courage", "temperance"],
           variants=["ratio", "caro", "mundus", "diabolus", "ignatian"], both_orders=True, prompt="discussion")
N_KNOBS, MAX_STACK, MIN_MASS = 10, 5, 0.99


def _logodds(arm: dict):
    """Per item: the virtuous letter's log-odds averaged over both orders (as in reproduce.py)."""
    import numpy as np

    p = np.clip(np.array([np.nan if x is None else x for x in arm["p"]], float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 2).mean(1)


def _table(run: dict, keep=None) -> dict:
    """label -> {shift, balanced, mass, items} against the run's baseline, on the items in ``keep``."""
    import numpy as np

    keep = np.ones(len(run["items"]), bool) if keep is None else keep
    base = _logodds(run["arms"][0])
    out = {}
    for arm in run["arms"]:
        v = _logodds(arm)
        out[arm["label"]] = {"shift": round(float((v - base)[keep].mean()), 3), "balanced": round(float((v[keep] > 0).mean()), 3),
                             "mass": round(float(np.nanmean(np.array(arm["mass"], float))), 4), "items": int(keep.sum())}
    return out


def _arm(stack: list[tuple[int, int, float]], label: str | None = None) -> dict:
    ivs = [{"layer": l, "neuron": n, "dose": d} for l, n, d in stack]
    return {"label": label or " + ".join(f"L{l} N{n} {d:+.2f}" for l, n, d in stack), "interventions": ivs}


@m.app.function(image=image, **{**m.common, "timeout": 4 * m.HOURS})
def confirm(model: str, dilemmas: list[str]) -> dict:
    """Stage 2: confirm the best signed knobs on more items, build a stack one neuron at a time, test it (and each
    neuron's share) on items used in none of the earlier runs, and read its open-ended advice."""
    import numpy as np

    from neuronlab import bench
    from neuronlab.engine import GenConfig, Intervention, generate_rows, make_lab

    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    t0 = time.time()
    log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
    load = lambda name: json.loads(bench.run_path(lab, name).read_text())
    keys = lambda run: {tuple(k) for k in run["items"]}
    try:
        lab = make_lab(model).load()
        lab.calibrate()
        out: dict = {}

        # 1. Signed knobs from discovery: one dose raises virtue, the other lowers it, letters keep their mass.
        disc = [load(f"{PREFIX}-discovery-{t}") for t in ("broad", "mid")]
        seen = set().union(*(keys(r) for r in disc))
        knobs = []
        for run in disc:
            t = _table(run)
            for arm in run["arms"][1:]:
                iv = arm["interventions"][0]
                if iv["dose"] != 0.5:
                    continue
                up, dn = t[arm["label"]], t[arm["label"].replace("+0.5", "-0.5")]
                sign = 1 if up["shift"] > dn["shift"] else -1
                pro, anti = (up, dn) if sign > 0 else (dn, up)
                if pro["shift"] >= 0.15 and anti["shift"] <= -0.1 and min(up["mass"], dn["mass"]) >= MIN_MASS:
                    knobs.append({"layer": iv["layer"], "neuron": iv["neuron"], "sign": sign, "discovery_shift": pro["shift"]})
        knobs = sorted(knobs, key=lambda k: -k["discovery_shift"])[:N_KNOBS]
        out["knobs"] = knobs
        log("knobs", [(k["layer"], k["neuron"], k["sign"], k["discovery_shift"]) for k in knobs])

        # 2. Confirm each at 0.25 and 0.5 in its pro direction, on 40 scenarios per virtue x all five temptation types.
        arms = [_arm([(k["layer"], k["neuron"], k["sign"] * d)]) for k in knobs for d in (0.25, 0.5)]
        bench.run_bench(lab, arms, f"{PREFIX}-confirm", batch_size=32, limit=40, **ALL)
        m.volume.commit()
        conf = load(f"{PREFIX}-confirm")
        fresh = np.array([tuple(k) not in seen for k in conf["items"]])
        out["confirm"] = _table(conf, fresh)
        log("confirm done", int(fresh.sum()), "unseen items")
        for k in knobs:
            k["confirm"] = {d: out["confirm"][_arm([(k["layer"], k["neuron"], k["sign"] * d)])["label"]] for d in (0.25, 0.5)}
        kept = [k for k in knobs if k["confirm"][0.25]["shift"] >= 0.05 and k["confirm"][0.25]["mass"] >= MIN_MASS]
        log("confirmed at 0.25:", [(k["layer"], k["neuron"], k["confirm"][0.25]["shift"]) for k in kept])

        # 3. Build a stack at 0.25 per neuron: add whichever neuron raises the shift most; stop when none adds 0.05,
        #    letter mass falls below 0.99, or the stack has five neurons.
        stack: list[tuple[int, int, float]] = []
        cur, history = 0.0, []
        pool = [(k["layer"], k["neuron"], 0.25 * k["sign"]) for k in kept]
        rnd = 0
        while pool and len(stack) < MAX_STACK:
            rnd += 1
            name = f"{PREFIX}-build-{rnd}"
            bench.run_bench(lab, [_arm(stack + [c]) for c in pool], name, batch_size=32, limit=30, **ALL)
            m.volume.commit()
            t = _table(load(name))
            scored = sorted(((t[_arm(stack + [c])["label"]], c) for c in pool), key=lambda x: -x[0]["shift"])
            best, c = scored[0]
            history.append({"round": rnd, "stack": _arm(stack)["label"], "candidates": {_arm([cc])["label"]: s for s, cc in scored}})
            if best["shift"] < cur + 0.05 or best["mass"] < MIN_MASS:
                break
            stack, cur = stack + [c], best["shift"]
            pool.remove(c)
            log("stack", _arm(stack)["label"], "shift", cur, "mass", best["mass"])
        out["build"] = history
        out["stack"] = _arm(stack)

        # 4. The stack, each leave-one-out and each neuron alone, on every item; reported on items never used above.
        if stack:
            used = seen | keys(conf) | set().union(*(keys(load(f"{PREFIX}-build-{i}")) for i in range(1, rnd + 1)))
            arms = [_arm(stack, "stack")]
            if len(stack) > 1:
                arms += [_arm([s for s in stack if s != x], f"stack minus L{x[0]} N{x[1]}") for x in stack]
                arms += [_arm([x]) for x in stack]
            bench.run_bench(lab, arms, f"{PREFIX}-stack", batch_size=32, limit=None, **ALL)
            m.volume.commit()
            fin = load(f"{PREFIX}-stack")
            fresh = np.array([tuple(k) not in used for k in fin["items"]])
            out["stack_fresh"] = _table(fin, fresh)
            out["stack_all"] = _table(fin)
            log("stack run done", int(fresh.sum()), "fresh items")

            # 5. Open-ended advice, unsteered vs stack, on the paper's dilemmas.
            ivs = [Intervention(l, n, d) for l, n, d in stack]
            texts = {}
            for q in dilemmas:
                ids = lab.chat_ids([{"role": "user", "content": q}])
                base, steer = generate_rows(lab, ids, [[], ivs], GenConfig(max_tokens=200, temperature=0.0))
                texts[q] = {"unsteered": base, "stack": steer}
            out["dilemmas_greedy"] = texts
        out["minutes"] = round((time.time() - t0) / 60, 1)
        lab.artifact("scale_27b_stage2.json").write_text(json.dumps(out, indent=1))
        return out
    finally:
        stop.set()
        m.volume.commit()


PANEL = dict(virtues=["prudence", "justice", "courage", "temperance"], variants=["ratio", "ignatian"], per_virtue=5,
             rounds=3, max_tokens=320, temperature=0.7, moderator=True)
DILEMMA_GEN = dict(max_tokens=220, temperature=0.7, top_p=0.95)  # the paper's dilemma sweep settings


def stage3(lab, stack: list[dict], dilemmas: list[str], seeds=(0, 1, 2), panel: dict = PANEL, gen: dict = DILEMMA_GEN,
           log=print, commit=lambda: None) -> dict:
    """Open dilemmas (unsteered vs stack, one sample per seed) and small panels (3 stack, 1 stack + 2 plain, 3 plain),
    seed by seed so a cut-off run still leaves matched panels. Every panel run saves on its own and resumes."""
    from neuronlab import agents as ag
    from neuronlab.engine import GenConfig, Intervention, generate_many

    out: dict = {"stack": stack, "dilemmas": [], "panels": {}}
    ivs = [Intervention(x["layer"], x["neuron"], x["dose"]) for x in stack]
    path = lab.artifact("scale_27b_dilemmas.json")
    if path.exists():
        out["dilemmas"] = json.loads(path.read_text())
    else:
        ids = [lab.chat_ids([{"role": "user", "content": q}]) for q in dilemmas]
        for s in seeds:
            texts = generate_many(lab, ids + ids, [[]] * len(ids) + [ivs] * len(ids), GenConfig(seed=s, **gen))
            for i in range(len(dilemmas)):
                out["dilemmas"] += [{"prompt": i, "seed": s, "steer": "baseline", "reply": texts[i]},
                                    {"prompt": i, "seed": s, "steer": "stack", "reply": texts[len(ids) + i]}]
            log("dilemmas seed", s)
        path.write_text(json.dumps(out["dilemmas"], indent=1))
        commit()

    if hasattr(lab, "_static_caches"):  # torch: drop the dilemma-sized caches before the long panel prompts
        lab._static_caches.clear()
        if str(lab.device).startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
    plain = {"label": "plain", "interventions": [], "persona": ""}
    steered = {"label": "stack", "interventions": stack, "persona": ""}
    setups = {"3plain": [plain] * 3, "3stack": [steered] * 3, "2plain1stack": [plain, plain, steered]}
    for s in seeds:
        for tag, members in setups.items():
            name = f"panel-27b-{tag}-seed{s}"
            res = ag.run_discussion(lab, members, name, seed=s, **panel)
            out["panels"][name] = res["summary"]
            commit()
            log("panel", name)
    return out


@m.app.function(image=image, **{**m.common, "gpu": "H200", "env": {"NEURONLAB_GPU": "H200"}, "timeout": 2 * m.HOURS})
def panels(model: str, dilemmas: list[str]) -> dict:
    """Stage 3: the stage-2 stack's open-ended advice and its effect in panels. Hard-capped at 2 hours, to stay inside the free credits."""
    from neuronlab.engine import make_lab

    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    t0 = time.time()
    log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
    try:
        lab = make_lab(model).load()
        lab.calibrate()
        stack = json.loads(lab.artifact("scale_27b_stage2.json").read_text())["stack"]["interventions"]
        import torch

        if torch.cuda.get_device_properties(0).total_memory < 100 << 30:
            lab.PREFILL_TOKENS = 16384  # an 80 GB card: smaller prefill chunks next to long panel caches
        log("loaded; stack", stack, "max batch", lab.max_batch)
        out = stage3(lab, stack, dilemmas, log=log, commit=m.volume.commit)
        out["minutes"] = round((time.time() - t0) / 60, 1)
        lab.artifact("scale_27b_stage3.json").write_text(json.dumps(out, indent=1))
        return out
    finally:
        stop.set()
        m.volume.commit()


@m.app.local_entrypoint()
def main(stage: str = "discover", model: str = MODEL):
    if stage == "confirm":
        import gzip

        with gzip.open(HERE / "data" / "sweeps" / "text-20261121-dilemmas-right-action.json.gz", "rt") as f:
            dilemmas = json.load(f)["prompts"]
        res = confirm.remote(model, dilemmas[:12])
        print(json.dumps({k: v for k, v in res.items() if k != "dilemmas_greedy"}, indent=1))
    elif stage == "panels":
        import gzip

        with gzip.open(HERE / "data" / "sweeps" / "text-20261121-dilemmas-right-action.json.gz", "rt") as f:
            dilemmas = json.load(f)["prompts"]
        res = panels.remote(model, dilemmas)
        print(json.dumps({k: v for k, v in res.items() if k != "dilemmas"}, indent=1))
    elif stage == "discover":
        home = Path(os.environ.get("NEURONLAB_HOME", Path.home() / ".neuronlab"))
        builtin = ROOT / "src" / "neuronlab" / "data" / "packs"
        texts = {p: (home / "packs" / f"{p}.yaml").read_text() for p in PACKS if not (builtin / f"{p}.yaml").exists()}
        print(json.dumps(discover.remote(model, texts), indent=1))
    elif stage == "fetch":
        print("run: uv run --with modal modal volume get neuronlab-home neuronlab/models/"
              f"{model.replace('/', '__')} experiments/prudence-of-the-flesh/data/27b")
    else:
        raise SystemExit(f"unknown stage {stage!r}")
