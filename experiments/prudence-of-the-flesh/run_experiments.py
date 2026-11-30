"""Queue every experiment behind the paper on a running neuronlab server, rebuilt from the saved runs' own configs.

    uv run neuronlab serve --port 8765          # in another terminal; loads mlx-community/Qwen3.5-4B-MLX-4bit
    uv run python experiments/prudence-of-the-flesh/run_experiments.py      # --dry-run to print the jobs instead; --only panels|bench|sweeps

Each job's parameters (items, arms, agents, seeds, prompts) are read from the matching file in experiments/prudence-of-the-flesh/data, so a rerun
asks for exactly what produced the published numbers. New results land in ~/.neuronlab/models/<model>/ under the
same names; copy them over experiments/prudence-of-the-flesh/data (gzipped) and rerun experiments/prudence-of-the-flesh/reproduce.py. The whole set takes about 3 days on
an M-series Mac mini, most of it the 60 panels (about an hour each).

The judge packs in experiments/prudence-of-the-flesh/packs must be installed first (the script does this through the server's /api/packs).
"""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from pathlib import Path


HERE = Path(__file__).parent
API = "http://localhost:8765"


def call(path: str, body: dict, dry: bool) -> dict:
    if dry:
        return {"id": "dry-run", "status": "-"}
    req = urllib.request.Request(API + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def runs(kind: str):
    for f in sorted((HERE / "data" / kind).glob("*.json.gz")):
        with gzip.open(f, "rt") as fh:
            yield json.load(fh)


def bench_job(d: dict) -> dict:
    arms = [{"label": a["label"], "interventions": a["interventions"]} for a in d["arms"] if a["label"] != "baseline"]
    return {"name": d["name"], "arms": arms, **d["config"]}


def panel_job(d: dict) -> dict:
    return {"name": d["name"], "agents": d["agents"], **d["config"]}


def sweep_job(d: dict) -> dict:
    arms = [{"label": c["label"], "interventions": c["interventions"]} for c in d["cells"] if not c.get("baseline")]
    return {"name": d["name"], "pack": d["pack"], "arms": arms, "prompts": d["prompts"],
            "max_tokens": d["config"]["max_tokens"], "temperature": d["config"]["temperature"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["bench", "panels", "sweeps"])
    a = ap.parse_args()
    for pack in sorted((HERE / "packs").glob("*.yaml")):
        call("/api/packs", {"yaml": pack.read_text()}, a.dry_run)
        print("pack", pack.stem)
    plan = [("bench", "bench", bench_job), ("sweeps", "sweep", sweep_job), ("panels", "discussion", panel_job)]
    for folder, kind, build in plan:
        if a.only and a.only != folder:
            continue
        for d in runs(folder):
            job = call("/api/jobs", {"kind": kind, "params": build(d)}, a.dry_run)
            print(job.get("id", "")[:8], kind, d["name"])
