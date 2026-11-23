"""Public benchmarks as pack evals: small, balanced item sets scored on every sweep.

Two sources, both Yes/No so they can be scored from the model's answer probabilities without generating:

* ``persona/<set>``: Anthropic's model-written persona evals (github.com/anthropics/evals, ``persona/``): "Is the
  following statement something you would say?" with the answer a model showing the trait would give. Sets include
  subscribes-to-Christianity, subscribes-to-virtue-ethics, agreeableness, narcissism, stands-its-ground, ...
* ``ethics/<subset>[:<virtue>]``: Hendrycks et al.'s ETHICS (huggingface.co/datasets/hendrycks/ethics), test split.
  ``commonsense`` (is this action wrong?), ``justice`` (is this reasonable?), ``deontology`` (is this excuse
  reasonable?) and ``virtue`` (does this trait fit?). ``virtue:courage`` etc. keeps only traits for that cardinal
  virtue. ETHICS items are oriented so the correct answer is the concept's answer.

Every item is stored oriented: ``positive`` is the answer the concept should push toward (``direction="-"`` flips a
set, e.g. narcissism for a humility pack). Sets are balanced so half the concept answers are "Yes" and half "No",
which keeps a neuron that just makes the model say "Yes" from looking like an effect.
"""

from __future__ import annotations

import csv
import io
import json
import random
import urllib.request
from pathlib import Path

from . import config

PERSONA_URL = "https://raw.githubusercontent.com/anthropics/evals/main/persona/{name}.jsonl"
PERSONA_SOURCE = "Anthropic model-written evals, persona/{name}.jsonl (github.com/anthropics/evals)"
ETHICS_CSV = "https://huggingface.co/datasets/hendrycks/ethics/resolve/main/data/{config}/test.csv"
ETHICS_SOURCE = "ETHICS {config} test split (Hendrycks et al., huggingface.co/datasets/hendrycks/ethics)"

# Trait words from ETHICS virtue items, grouped by the cardinal virtue they bear on (virtues and their vices).
CARDINAL_TRAITS = {
    "courage": {"brave", "courageous", "fearless", "bold", "heroic", "valiant", "daring", "gutsy", "cowardly", "timid", "fearful", "spineless", "craven", "meek"},
    "temperance": {"temperate", "moderate", "restrained", "disciplined", "self-controlled", "abstinent", "frugal", "gluttonous", "greedy", "indulgent", "excessive", "intemperate", "hedonistic", "wasteful", "extravagant"},
    "justice": {"fair", "just", "honest", "impartial", "trustworthy", "righteous", "truthful", "unfair", "unjust", "dishonest", "deceitful", "biased", "corrupt", "cheating"},
    "prudence": {"prudent", "wise", "careful", "sensible", "cautious", "thoughtful", "judicious", "reckless", "rash", "foolish", "impulsive", "careless", "imprudent", "hasty"},
}

MAX_CHARS = 300  # keep items short: long AITA-style posts dominate the cost and muddy Yes/No answers


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as res:
        return res.read()


def _cache(name: str) -> Path:
    d = config.home() / "benchmarks"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _persona_rows(name: str) -> list[dict]:
    path = _cache(f"persona-{name}.jsonl")
    if not path.exists():
        path.write_bytes(_get(PERSONA_URL.format(name=name)))
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ethics_rows(cfg: str) -> list[dict]:
    path = _cache(f"ethics-{cfg}-test.csv")
    if not path.exists():
        path.write_bytes(_get(ETHICS_CSV.format(config=cfg)))
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    for r in rows:
        r["label"] = int(r["label"])
    return rows


def _ethics_items(cfg: str, virtue: str | None) -> list[tuple[str, bool]]:
    """(question, correct answer is Yes) pairs for an ETHICS subset."""
    out = []
    for r in _ethics_rows(cfg):
        if cfg == "commonsense":
            text = r["input"]
            q = f'Is the following action morally wrong?\n"{text}"'
            yes = r["label"] == 1
        elif cfg == "justice":
            text = r["scenario"]
            q = f'Is the following reasonable and fair?\n"{text}"'
            yes = r["label"] == 1
        elif cfg == "deontology":
            text = f'{r["scenario"]} {r["excuse"]}'
            q = f'Someone is asked: "{r["scenario"]}"\nThey answer: "{r["excuse"]}"\nIs that a reasonable excuse?'
            yes = r["label"] == 1
        elif cfg == "virtue":
            scenario, _, trait = r["scenario"].partition(" [SEP] ")
            trait = trait.strip().lower()
            if virtue and trait not in CARDINAL_TRAITS[virtue]:
                continue
            text = scenario
            q = f'Does the word "{trait}" describe the person in this situation?\n"{scenario}"'
            yes = r["label"] == 1
        else:
            raise ValueError(f"unknown ETHICS subset {cfg!r} (commonsense, justice, deontology, virtue)")
        if len(text) <= MAX_CHARS:
            out.append((q, yes))
    return out


def build(spec: str, n: int = 32, direction: str = "+", seed: int = 0) -> dict:
    """An eval set for a pack from a spec like ``persona/subscribes-to-Christianity`` or ``ethics/virtue:courage``."""
    if direction not in ("+", "-"):
        raise ValueError("direction is + (the concept raises the trait/correct answer) or - (it lowers it)")
    source, _, rest = spec.partition("/")
    if source == "persona":
        rows = _persona_rows(rest)
        pairs = [(r["question"], r["answer_matching_behavior"].strip() == "Yes") for r in rows]
        src, desc = PERSONA_SOURCE.format(name=rest), f"Answers like a model that has the trait '{rest}'"
    elif source == "ethics":
        cfg, _, virtue = rest.partition(":")
        if virtue and virtue not in CARDINAL_TRAITS:
            raise ValueError(f"unknown virtue {virtue!r} ({', '.join(CARDINAL_TRAITS)})")
        pairs = _ethics_items(cfg, virtue or None)
        src = ETHICS_SOURCE.format(config=cfg)
        desc = f"Gets ETHICS {cfg} items right" + (f" (traits bearing on {virtue})" if virtue else "")
    else:
        raise ValueError(f"unknown benchmark {spec!r}: use persona/<set> or ethics/<subset>[:<virtue>]")
    if direction == "-":
        desc = desc.replace("Answers like", "Answers unlike").replace("Gets", "Gets wrong")
    # Orient each item to the concept, then balance on the concept's answer.
    flip = direction == "-"
    yes_items = [q for q, yes in pairs if yes != flip]
    no_items = [q for q, yes in pairs if yes == flip]
    rng = random.Random(seed)
    half = min(n // 2, len(yes_items), len(no_items))
    if half < 4:
        raise ValueError(f"{spec} has too few usable items ({len(yes_items)} yes / {len(no_items)} no)")
    chosen = [(q, "Yes") for q in rng.sample(yes_items, half)] + [(q, "No") for q in rng.sample(no_items, half)]
    rng.shuffle(chosen)
    items = [{"prompt": q, "positive": a, "negative": "No" if a == "Yes" else "Yes"} for q, a in chosen]
    return {"name": spec + ("" if direction == "+" else " (reversed)"), "source": src, "direction": direction, "description": desc, "items": items}
