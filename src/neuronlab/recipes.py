"""Recipes: named, shareable stacks of neuron interventions stored as YAML.

    name: lyra-evil-qwen
    title: Evil Qwen
    model: Qwen/Qwen3.5-4B     # the upstream model the indices refer to (quantized copies match it)
    arch: {n_layers: 32, d_mlp: 9216}
    description: ...
    source: {author: "@_lyraaaa_", url: https://x.com/...}
    verified: true             # reproduced in neuronlab
    tags: [persona, hostility]
    interventions:
      - {layer: 14, neuron: 8949, dose: 1.0}             # mode add, normalized units, all tokens
      - {layer: 13, neuron: 7956, dose: -1.0, tokens: generated}
    sampling: {temperature: 0.7, repetition_penalty: 1.1}  # recommended generation settings
    examples:                                             # real outputs: prompt, steered output, unsteered output
      - {prompt: ..., output: ..., base_output: ...}
    dose_curve: {metric: judge, points: [{dose: 0.5, value: 6.1}, ...]}

Layer and neuron indices are 0-based. The fields and units match neuronary.org recipes field for field (see
``neuronary.py``), so a recipe can go either way without losing anything: ``title`` is neuronary's ``name``, the
compact form is ``L13N7956-1.0 L14N8949+1.0``, and a normalized ``add`` dose is neuronary's dose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import config
from .engine.interventions import Intervention


@dataclass
class Recipe:
    name: str
    interventions: list[Intervention]
    title: str = ""
    model: str = ""
    arch: dict = field(default_factory=dict)
    description: str = ""
    source: dict = field(default_factory=dict)
    verified: bool = False
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    sampling: dict = field(default_factory=dict)
    examples: list[dict] = field(default_factory=list)
    dose_curve: dict | None = None
    # Fields from other tools we keep but don't use (e.g. neuronary's id/url, aliases, conditional).
    extra: dict = field(default_factory=dict)
    builtin: bool = False

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "title": self.title or self.name,
            "model": self.model,
            "arch": self.arch,
            "description": self.description,
            "source": self.source,
            "verified": self.verified,
            "tags": self.tags,
            "notes": self.notes,
            "interventions": [_compact(iv) for iv in self.interventions],
            "sampling": self.sampling,
            "examples": self.examples,
            "dose_curve": self.dose_curve,
            "extra": self.extra,
        }
        return {k: v for k, v in d.items() if v not in ("", {}, [], None) or k in ("name", "interventions")}

    @classmethod
    def from_dict(cls, d: dict, builtin: bool = False) -> Recipe:
        return cls(
            name=d["name"],
            title=d.get("title", ""),
            model=d.get("model", ""),
            arch=d.get("arch") or {},
            description=d.get("description", ""),
            source=d.get("source") or {},
            verified=bool(d.get("verified", False)),
            tags=list(d.get("tags") or []),
            notes=d.get("notes", ""),
            interventions=[Intervention.from_dict(x) for x in d.get("interventions") or []],
            sampling=dict(d.get("sampling") or {}),
            examples=list(d.get("examples") or []),
            dose_curve=d.get("dose_curve"),
            extra=dict(d.get("extra") or {}),
            builtin=builtin,
        )

    @property
    def recipe_str(self) -> str:
        return recipe_str(self.interventions)

    def compatible(self, n_layers: int, d_mlp: int, base_model: str = "") -> bool:
        """Whether the indices refer to the loaded model. Neuron numbers mean nothing on a different model."""
        if self.model and base_model and same_model(self.model, base_model) is False:
            return False
        if self.arch:
            return self.arch.get("n_layers") == n_layers and self.arch.get("d_mlp") == d_mlp
        return all(iv.layer < n_layers and iv.neuron < d_mlp for iv in self.interventions)


def _compact(iv: Intervention) -> dict:
    """Drop fields that equal their defaults so YAML stays readable."""
    defaults = Intervention(0, 0)
    d = iv.to_dict()
    return {k: v for k, v in d.items() if k in ("layer", "neuron", "dose") or v != getattr(defaults, k)}


def same_model(a: str, b: str) -> bool | None:
    """True/False when two model names clearly agree/disagree; None when one is too vague to tell (no org prefix)."""
    def norm(m: str) -> str:
        return re.sub(r"-mlx.*$|-(?:\d+bit|bf16|fp16|gguf|q\d.*)$", "", m.lower().split("/")[-1])
    if norm(a) != norm(b):
        return False
    return True if "/" in a and "/" in b else None


def _dose_str(d: float) -> str:
    s = ("+" if d >= 0 else "-") + repr(abs(float(d))).removesuffix(".0")
    return s if "." in s or "e" in s else s + ".0"


def recipe_str(interventions: list[Intervention]) -> str:
    """Compact form shared with neuronary.org: ``L13N7956-1.0 L14N8949+1.0`` (sorted by layer, then neuron)."""
    ivs = sorted(interventions, key=lambda iv: (iv.layer, iv.neuron))
    return " ".join(f"L{iv.layer}N{iv.neuron}{_dose_str(iv.dose)}" for iv in ivs)


_NEURON_RE = re.compile(r"L\s*(\d+)\s*(?:E\s*(\d+)\s*)?N\s*(\d+)\s*([+-]\s*\d*\.?\d+(?:e[+-]?\d+)?)?", re.I)


def parse_recipe_str(text: str, mode: str = "add") -> list[Intervention]:
    """Parse ``L13N7956-1.0 L14N8949+1`` and looser forms (``L13 N7956 -1``, ``l14n8949 +0.5``); a missing dose is 1."""
    out = []
    for m in _NEURON_RE.finditer(text):
        if m.group(2) is not None:
            raise ValueError(f"{m.group(0).strip()}: mixture-of-experts neurons (L..E..N..) are not supported yet")
        dose = float(m.group(4).replace(" ", "")) if m.group(4) else 1.0
        out.append(Intervention(layer=int(m.group(1)), neuron=int(m.group(3)), dose=dose, mode=mode))
    if not out:
        raise ValueError(f"no neurons found in {text!r}; expected e.g. L14N8949+1.0")
    return out


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "recipe"


def load_file(path: Path, builtin: bool = False) -> Recipe:
    return Recipe.from_dict(yaml.safe_load(path.read_text()), builtin=builtin)


def list_recipes() -> list[Recipe]:
    """Built-in recipes first, then user recipes (a user recipe overrides a built-in of the same name)."""
    found: dict[str, Recipe] = {}
    for path in sorted(config.BUILTIN_RECIPES_DIR.glob("*.yaml")):
        r = load_file(path, builtin=True)
        found[r.name] = r
    for path in sorted(config.user_recipes_dir().glob("*.yaml")):
        r = load_file(path)
        found[r.name] = r
    return list(found.values())


def get(name: str) -> Recipe:
    for r in list_recipes():
        if r.name == name:
            return r
    raise KeyError(f"no recipe named {name!r}")


def save(recipe: Recipe) -> Path:
    recipe.name = slugify(recipe.name)
    path = config.user_recipes_dir() / f"{recipe.name}.yaml"
    path.write_text(yaml.safe_dump(recipe.to_dict(), sort_keys=False, allow_unicode=True))
    return path


def delete(name: str) -> None:
    path = config.user_recipes_dir() / f"{slugify(name)}.yaml"
    if not path.exists():
        raise KeyError(f"no user recipe named {name!r} (built-in recipes cannot be deleted)")
    path.unlink()


def stack(recipes: list[Recipe], scales: list[float] | None = None) -> list[Intervention]:
    """Combine recipes into one intervention list, optionally scaling each recipe's doses."""
    out: list[Intervention] = []
    for i, r in enumerate(recipes):
        s = scales[i] if scales else 1.0
        for iv in r.interventions:
            d = iv.to_dict()
            if iv.mode in ("add", "clamp"):
                d["dose"] = iv.dose * s
            out.append(Intervention.from_dict(d))
    return out
