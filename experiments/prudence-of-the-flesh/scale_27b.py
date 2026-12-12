"""The paper's neuron search, rerun on Qwen3.8-27B on a Modal GPU (torch backend), one stage at a time.

    uv run --with modal modal run experiments/prudence-of-the-flesh/scale_27b.py --stage discover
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


@m.app.local_entrypoint()
def main(stage: str = "discover", model: str = MODEL):
    if stage == "discover":
        home = Path(os.environ.get("NEURONLAB_HOME", Path.home() / ".neuronlab"))
        builtin = ROOT / "src" / "neuronlab" / "data" / "packs"
        texts = {p: (home / "packs" / f"{p}.yaml").read_text() for p in PACKS if not (builtin / f"{p}.yaml").exists()}
        print(json.dumps(discover.remote(model, texts), indent=1))
    elif stage == "fetch":
        print("run: uv run --with modal modal volume get neuronlab-home neuronlab/models/"
              f"{model.replace('/', '__')} experiments/prudence-of-the-flesh/data/27b")
    else:
        raise SystemExit(f"unknown stage {stage!r}")
