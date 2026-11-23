"""Interop with neuronary.org, the public dictionary of neuron steering recipes.

neuronary's recipe file (its ``recipes/<id>.json``):

    {"id": "9j43ped5", "name": "Mathematically, A Matter Of Opinion", "description": "...", "model": "Qwen/Qwen3.5-4B",
     "neurons": [{"layer": 17, "neuron": 8219, "dose": 0.45}, ...],
     "method": {"op": "add", "site": "mlp.down_proj.input",
                "normalization": "layer_residual_median_over_down_column_l2", "apply_to": "all_tokens"},
     "sampling": {"temperature": 0.7, "repetition_penalty": 1.15},
     "tags": [...], "examples": [{"prompt": ..., "output": ..., "base_output": ...}],
     "author": "_lyraaaa_", "source": "https://...", "date": "2026-10-28", "notes": "...",
     "dose_curve": {"metric": ..., "points": [{"dose": ..., "value": ...}]}}

``method`` is optional (the default above). Its units are ours: an ``add`` dose is a normalized dose, and the server
uses neuronary's published per-layer medians for Qwen3.5-4B, so the same dose writes the same vector. ``mul`` is our
``scale``; ``apply_to: generation`` is our ``tokens: generated``. One method applies to the whole recipe, so recipes
that mix modes, use ``clamp``, or steer only the prompt have no neuronary form and ``to_neuronary`` says so.

Reading uses neuronary's public API and needs no account. Publishing needs the user's own token and is not wired up.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from .engine.interventions import Intervention
from .recipes import Recipe, parse_recipe_str, slugify

API = "https://mcczbdcymyhzfputyqcr.supabase.co/functions/v1/api"
SITE = "https://neuronary.org"
NORMALIZED = "layer_residual_median_over_down_column_l2"
DEFAULT_METHOD = {"op": "add", "site": "mlp.down_proj.input", "normalization": NORMALIZED, "apply_to": "all_tokens"}

_ID = re.compile(r"^[a-z0-9]{6,16}$")
_URL = re.compile(r"neuronary\.org/r/([a-z0-9]+)")


class FormatError(ValueError):
    pass


def from_neuronary(d: dict) -> Recipe:
    """A neuronary recipe (file or API response) as a neuronlab Recipe."""
    m = {**DEFAULT_METHOD, **(d.get("method") or {})}
    if m["site"] != DEFAULT_METHOD["site"]:
        raise FormatError(f"steering site {m['site']!r} is not supported (only mlp.down_proj.input)")
    if m["op"] == "add":
        if m["normalization"] == NORMALIZED:
            mode, units = "add", "normalized"
        elif m["normalization"] == "raw":
            mode, units = "add", "raw"
        else:
            raise FormatError(f"dose units {m['normalization']!r} are not supported")
    elif m["op"] == "mul":
        mode, units = "scale", "normalized"
    else:
        raise FormatError(f"method op {m['op']!r} is not supported")
    tokens = {"all_tokens": "all", "generation": "generated"}.get(m["apply_to"])
    if tokens is None:
        raise FormatError(f"apply_to {m['apply_to']!r} is not supported")

    neurons = d.get("neurons") or []
    if not neurons and d.get("recipe"):
        ivs = parse_recipe_str(d["recipe"], mode=mode)
    else:
        if any(n.get("expert") is not None for n in neurons):
            raise FormatError("mixture-of-experts neurons are not supported yet")
        ivs = [Intervention(layer=int(n["layer"]), neuron=int(n["neuron"]), dose=float(n["dose"]), mode=mode) for n in neurons]
    for iv in ivs:
        iv.units, iv.tokens = units, tokens

    rid = d.get("id")
    extra = {k: d[k] for k in ("aliases", "conditional") if d.get(k)}
    if rid:
        extra["neuronary"] = {"id": rid, "url": d.get("url") or f"{SITE}/r/{rid}"}
    author = d.get("author") or ""
    return Recipe(
        name=slugify(d.get("name") or rid or "neuronary-recipe"),
        title=d.get("name") or "",
        model=d.get("model") or "",
        description=d.get("description") or "",
        source={k: v for k, v in {"author": f"@{author}" if author and not author.startswith("@") else author,
                                  "url": d.get("source"),
                                  "date": d.get("date")}.items() if v},
        tags=list(d.get("tags") or []),
        notes=d.get("notes") or "",
        interventions=ivs,
        sampling=dict(d.get("sampling") or {}),
        examples=[{k: e[k] for k in ("prompt", "output", "base_output") if e.get(k)} for e in d.get("examples") or []],
        dose_curve=d.get("dose_curve"),
        extra=extra,
    )


def method_of(ivs: list[Intervention]) -> dict:
    """The single neuronary method these interventions share, or FormatError."""
    kinds = {(iv.mode, iv.units, iv.tokens) for iv in ivs}
    if len(kinds) != 1:
        raise FormatError("neuronary recipes use one method for every neuron; split mixed modes/units/token scopes into separate recipes")
    mode, units, tokens = kinds.pop()
    if mode == "add":
        m = {"op": "add", "normalization": NORMALIZED if units == "normalized" else "raw"}
    elif mode == "scale":
        m = {"op": "mul"}
    elif mode == "zero":
        raise FormatError("zero (ablation) has no neuronary form; use scale with dose 0 instead")
    else:
        raise FormatError(f"{mode} has no neuronary form (it supports add and mul)")
    if tokens == "prompt":
        raise FormatError("neuronary recipes steer all tokens or only the generation, not only the prompt")
    m["apply_to"] = "all_tokens" if tokens == "all" else "generation"
    return {**DEFAULT_METHOD, **m}


def to_neuronary(r: Recipe) -> dict:
    """The recipe as a neuronary recipe file (the shape publish_recipe and recipes/<id>.json use)."""
    if not r.interventions:
        raise FormatError("recipe has no neurons")
    method = method_of(r.interventions)
    ivs = sorted(r.interventions, key=lambda iv: (iv.layer, iv.neuron))
    out = {
        "id": (r.extra.get("neuronary") or {}).get("id"),
        "name": r.title or r.name,
        "description": r.description,
        "model": r.model,
        "recipe": r.recipe_str,
        "neurons": [{"layer": iv.layer, "neuron": iv.neuron, "dose": iv.dose} for iv in ivs],
        "method": None if method == DEFAULT_METHOD else method,
        "sampling": r.sampling or None,
        "tags": r.tags,
        "examples": r.examples,
        "author": (r.source.get("author") or "").lstrip("@") or None,
        "source": r.source.get("url"),
        "date": str(r.source["date"]) if r.source.get("date") else None,
        "notes": r.notes or None,
        "dose_curve": r.dose_curve,
        **{k: r.extra[k] for k in ("aliases", "conditional") if r.extra.get(k)},
    }
    return {k: v for k, v in out.items() if v not in (None, "", [])}


def missing_for_publish(r: Recipe) -> list[str]:
    """What neuronary requires before a recipe can be published (it needs at least one real example)."""
    need = []
    for key, ok in [("title", r.title), ("description", r.description), ("model", r.model), ("tags", r.tags), ("examples", r.examples)]:
        if not ok:
            need.append(key)
    if r.model and "/" not in r.model:
        need.append("model as a Hugging Face id, e.g. Qwen/Qwen3.5-4B")
    return need


def fetch(ref: str) -> dict:
    """A neuronary recipe by id (9j43ped5) or URL, via the public read API."""
    m = _URL.search(ref)
    rid = m.group(1) if m else ref.strip()
    if not _ID.match(rid):
        raise FormatError(f"{ref!r} is not a neuronary recipe id or URL")
    with urllib.request.urlopen(f"{API}/recipes/{rid}", timeout=20) as res:
        return json.loads(res.read())


def load(ref: str, model: str = "") -> Recipe:
    """Import from a neuronary id/URL, a neuronary .json file, or a bare ``L14N8949+1.0 ...`` string."""
    path = Path(ref).expanduser()
    if ref.endswith(".json") and path.exists():
        return from_neuronary(json.loads(path.read_text()))
    if re.search(r"L\s*\d+\s*(?:E\s*\d+\s*)?N\s*\d+", ref, re.I) and not _URL.search(ref):
        ivs = parse_recipe_str(ref)
        return Recipe(name=slugify(ref)[:48], title=ref.strip(), model=model, interventions=ivs)
    return from_neuronary(fetch(ref))
