"""Causal sweeps: steer candidate neurons (or whole recipes) and grade what comes out.

An *arm* is a labelled intervention list: one (neuron, dose) cell, a recipe, or
a stack of recipes. A sweep generates each arm's reply to each prompt, batching
all arms of one prompt into one forward pass, then grades every reply against
the unsteered baseline.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..engine import GenConfig, Intervention, Lab, generate_rows
from . import grade
from .packs import Pack


@dataclass
class Arm:
    label: str
    interventions: list[Intervention]
    meta: dict = field(default_factory=dict)


def neuron_arms(candidates: list[dict], doses: list[float]) -> list[Arm]:
    """One arm per candidate x dose; dose sign is flipped for candidates with sign -1."""
    arms = []
    for c in candidates:
        sign = c.get("sign", 1)
        for d in doses:
            dose = d * sign
            arms.append(Arm(
                f"L{c['layer']} N{c['neuron']} {dose:+g}",
                [Intervention(c["layer"], c["neuron"], dose)],
                {"layer": c["layer"], "neuron": c["neuron"], "dose": dose},
            ))
    return arms


def run_sweep(
    lab: Lab,
    pack: Pack | None,
    arms: list[Arm],
    prompts: list[str],
    cfg: GenConfig = GenConfig(max_tokens=64, temperature=0.7, seed=0),
    batch_size: int = 16,
    name: str | None = None,
    progress=None,
) -> dict:
    t0 = time.time()
    all_arms = [Arm("baseline", [], {"baseline": True})] + arms
    replies: list[list[str]] = [[""] * len(prompts) for _ in all_arms]
    steps = len(prompts) * math.ceil(len(all_arms) / batch_size)
    step = 0
    for p_i, prompt in enumerate(prompts):
        ids = lab.chat_ids([{"role": "user", "content": prompt}])
        for start in range(0, len(all_arms), batch_size):
            chunk = all_arms[start : start + batch_size]
            texts = generate_rows(lab, ids, [a.interventions for a in chunk], cfg)
            for j, t in enumerate(texts):
                replies[start + j][p_i] = t.strip()
            step += 1
            if progress:
                progress("generating", step, steps)

    # Grade every reply with the unsteered model.
    flat_q = [prompts[p] for _ in all_arms for p in range(len(prompts))]
    flat_r = [r for arm_replies in replies for r in arm_replies]
    def step(stage):
        return (lambda d, t: progress(stage, d, t)) if progress else None

    if progress:
        progress("grading coherence", 0, 1)
    ppl = np.array(grade.perplexity(lab, flat_q, flat_r, progress=step("grading coherence"))).reshape(len(all_arms), len(prompts))
    judged = None
    if pack and pack.judge.get("question"):
        if progress:
            progress("judging", 0, 1)
        judged = np.array(grade.judge(lab, flat_q, flat_r, pack.judge["question"], progress=step("judging"))).reshape(len(all_arms), len(prompts))
    probe = None
    if pack and pack.probes:
        starts = range(0, len(all_arms), batch_size)
        parts = []
        for k, s in enumerate(starts):
            if progress:
                progress("probing", k, len(starts))
            parts.append(grade.probe_margins(lab, pack.probes, [a.interventions for a in all_arms[s : s + batch_size]]))
        probe = np.concatenate(parts)
    # Benchmark eval sets: per arm, the share of items answered the concept's way and the mean margin.
    evals: dict[str, np.ndarray] = {}
    if pack and pack.evals:
        starts = range(0, len(all_arms), batch_size)
        total = len(starts) * len(pack.evals)
        for e_i, ev in enumerate(pack.evals):
            parts = []
            for k, s in enumerate(starts):
                if progress:
                    progress("benchmarks", e_i * len(starts) + k, total)
                parts.append(grade.item_margins(lab, ev["items"], [a.interventions for a in all_arms[s : s + batch_size]]))
            evals[ev["name"]] = np.concatenate(parts)

    lex_pos = (pack.lexicon.get("positive") if pack else None) or []
    base_ppl = float(np.nanmedian(ppl[0]))
    cells = []
    for a_i, arm in enumerate(all_arms):
        texts = replies[a_i]
        cell = {
            "label": arm.label,
            **arm.meta,
            "interventions": [iv.to_dict() for iv in arm.interventions],
            # None when no reply had two tokens to score (e.g. the arm only ever emitted end-of-turn).
            "ppl": _finite(np.nanmedian(ppl[a_i])) if not np.isnan(ppl[a_i]).all() else None,
            "distinct2": float(np.mean([grade.distinct2(t) for t in texts])),
            "lexicon": float(np.mean([grade.lexicon_rate(t, lex_pos) for t in texts])) if lex_pos else None,
            "judge": float(np.mean(judged[a_i])) if judged is not None else None,
            "probe": float(probe[a_i]) if probe is not None else None,
            "evals": {ev_name: {"acc": float((m[a_i] > 0).mean()), "margin": float(m[a_i].mean())} for ev_name, m in evals.items()},
            "samples": [{"prompt": prompts[p], "reply": texts[p]} for p in range(len(prompts))],
        }
        # Coherent: perplexity within 4x of baseline and not looping.
        cell["coherent"] = bool(cell["ppl"] is not None and cell["ppl"] < max(4 * base_ppl, 30) and cell["distinct2"] > 0.5)
        cells.append(cell)

    base = cells[0]
    for c in cells:
        c["judge_gain"] = (c["judge"] - base["judge"]) if c["judge"] is not None else None
        c["probe_gain"] = (c["probe"] - base["probe"]) if c["probe"] is not None else None
        for ev_name, ev in c["evals"].items():
            ev["acc_gain"] = ev["acc"] - base["evals"][ev_name]["acc"]
        # bench: mean change across eval sets in the share of items answered the concept's way (0.1 = 10 points).
        c["bench_gain"] = float(np.mean([ev["acc_gain"] for ev in c["evals"].values()])) if c["evals"] else None
        gain = c["judge_gain"] if c["judge_gain"] is not None else (c["probe_gain"] or 0.0)
        c["score"] = float(gain if c["coherent"] else gain - 10)

    result = {
        "name": name or f"sweep-{time.strftime('%Y%m%d-%H%M%S')}",
        "pack": pack.name if pack else None,
        "pack_version": pack.version if pack else None,
        "model_id": lab.model_id,
        "model": lab.run_meta(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "prompts": prompts,
        "config": {"max_tokens": cfg.max_tokens, "temperature": cfg.temperature, "top_p": cfg.top_p, "seed": cfg.seed},
        "cells": cells,
    }
    out = lab.artifact("sweeps")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{result['name']}.json").write_text(json.dumps(result, indent=2))
    return result


def list_sweeps(lab: Lab) -> list[dict]:
    out = lab.artifact("sweeps")
    if not out.exists():
        return []
    rows = []
    for p in sorted(out.glob("*.json"), reverse=True):
        d = json.loads(p.read_text())
        best = max(d["cells"][1:], key=lambda c: c["score"], default=None)
        rows.append({"name": d["name"], "pack": d["pack"], "created": d["created"], "n_cells": len(d["cells"]) - 1,
                     "best": best["label"] if best else None})
    return rows


def load_sweep(lab: Lab, name: str) -> dict:
    d = json.loads((lab.artifact("sweeps") / f"{name}.json").read_text())
    for c in d.get("cells", []):  # older sweeps stored NaN perplexity for empty replies, which JSON can't carry
        c["ppl"] = _finite(c.get("ppl"))
    return d


def _finite(x) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None
