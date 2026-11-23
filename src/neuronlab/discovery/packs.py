"""Concept packs: the contrast data that defines a concept to search for.

A pack has groups (``positive``, ``neutral``, optionally ``negative``). Each
group gets its examples from any of:

* ``texts``: literal passages, read as plain text;
* ``persona``: a system prompt. The unsteered model answers the shared
  questions under that persona, and the replies are then read back *without*
  the system prompt, so the contrast lives in the reply tokens only.

Packs also carry grading material: a ``lexicon``, logprob ``probes`` and a
``judge`` question. See data/packs/kindness.yaml. Optional ``evals`` are sets of
items from public benchmarks (see benchmarks.py), scored by every sweep as the
share of items each arm answers the concept's way.

Packs are versioned. Every save through ``save`` bumps ``version`` and keeps the
previous file in ``~/.neuronlab/packs/_history/<name>/v<N>.yaml``; editing a
built-in pack saves a user copy that shadows it. Screens and sweeps record the
version they ran on, so the app can tell when a screen predates an edit.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import yaml

from .. import config
from ..engine import Lab

N_DISCOVERY_QUESTIONS = 24


@dataclass
class Example:
    """One sequence to read: token ids plus a 0/1 mask of the tokens to count."""

    ids: list[int]
    mask: list[int]
    text: str = ""


@dataclass
class Pack:
    name: str
    title: str
    description: str
    groups: dict[str, dict]
    lexicon: dict[str, list[str]] = field(default_factory=dict)
    probes: list[dict] = field(default_factory=list)
    judge: dict = field(default_factory=dict)
    questions: list[str] = field(default_factory=list)
    evals: list[dict] = field(default_factory=list)
    builtin: bool = False
    version: int = 1
    updated: str = ""
    custom_questions: bool = False
    edits_builtin: bool = False  # a user copy that shadows a built-in pack of the same name

    @property
    def discovery_questions(self) -> list[str]:
        return self.questions[:N_DISCOVERY_QUESTIONS]

    @property
    def validation_questions(self) -> list[str]:
        return self.questions[N_DISCOVERY_QUESTIONS:]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "groups": self.groups,
            "lexicon": self.lexicon,
            "probes": self.probes,
            "judge": self.judge,
            "builtin": self.builtin,
            "version": self.version,
            "updated": self.updated,
            "edits_builtin": self.edits_builtin,
            "questions": self.questions if self.custom_questions else None,
            "n_questions": len(self.questions),
            "evals": [{k: v for k, v in e.items() if k != "items"} | {"n": len(e["items"]), "items": e["items"]} for e in self.evals],
            "screen_key": self.screen_key,
        }

    @property
    def screen_key(self) -> str:
        """Fingerprint of what a screen reads (groups and discovery questions). Edits to grading material or evals
        leave it unchanged, so they don't make an existing screen out of date."""
        return screen_key(self.groups, self.discovery_questions)


def _shared_questions() -> list[str]:
    return yaml.safe_load((config.BUILTIN_PACKS_DIR / "_questions.yaml").read_text())["questions"]


def _load(path: Path, builtin: bool) -> Pack:
    return _from_dict(yaml.safe_load(path.read_text()), builtin)


def _from_dict(d: dict, builtin: bool = False) -> Pack:
    return Pack(
        name=d["name"],
        title=d.get("title", d["name"]),
        description=d.get("description", ""),
        groups=d["groups"],
        lexicon=d.get("lexicon") or {},
        probes=d.get("probes") or [],
        judge=d.get("judge") or {},
        questions=d.get("questions") or _shared_questions(),
        evals=d.get("evals") or [],
        builtin=builtin,
        version=int(d.get("version") or 1),
        updated=str(d.get("updated") or ""),
        custom_questions=bool(d.get("questions")),
    )


def list_packs() -> list[Pack]:
    found: dict[str, Pack] = {}
    for path in sorted(config.BUILTIN_PACKS_DIR.glob("*.yaml")):
        if not path.name.startswith("_"):
            p = _load(path, builtin=True)
            found[p.name] = p
    for path in sorted(config.user_packs_dir().glob("*.yaml")):
        p = _load(path, builtin=False)
        p.edits_builtin = p.name in found and found[p.name].builtin
        found[p.name] = p
    return list(found.values())


def get(name: str) -> Pack:
    for p in list_packs():
        if p.name == name:
            return p
    raise KeyError(f"no pack named {name!r}")


def save_yaml(text: str) -> Pack:
    return save(yaml.safe_load(text))


_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_KEY_ORDER = ["name", "title", "version", "updated", "description", "groups", "lexicon", "probes", "judge", "questions", "evals"]


def screen_key(groups: dict, discovery_questions: list[str]) -> str:
    blob = json.dumps({"groups": groups, "questions": discovery_questions}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def validate(d: dict) -> dict:
    """A clean pack dict (only known keys, empty parts dropped), or ValueError saying what to fix."""
    name = str(d.get("name") or "").strip()
    if not _NAME.match(name):
        raise ValueError("name must be lowercase letters, numbers and dashes, e.g. 'warm-humor'")
    groups = {}
    for g, spec in (d.get("groups") or {}).items():
        if g not in ("positive", "neutral", "negative") or spec is None:
            continue
        texts = [t.strip() for t in spec.get("texts") or [] if t and t.strip()]
        persona = (spec.get("persona") or "").strip() or None
        out = {"label": (spec.get("label") or g).strip()}
        if texts:
            out["texts"] = texts
        else:
            out["persona"] = persona
        groups[g] = out
    if "positive" not in groups or "neutral" not in groups:
        raise ValueError("a pack needs a concept group (positive) and a comparison group (neutral)")
    if not (groups["positive"].get("persona") or groups["positive"].get("texts")):
        raise ValueError("the concept group needs a persona or some example texts")
    if "negative" in groups and not (groups["negative"].get("persona") or groups["negative"].get("texts")):
        del groups["negative"]
    probes = []
    for i, pr in enumerate(d.get("probes") or []):
        vals = [str(pr.get(k) or "") for k in ("prompt", "positive", "negative")]
        if not any(v.strip() for v in vals):
            continue
        if not all(v.strip() for v in vals):
            raise ValueError(f"probe {i + 1} needs a prompt and both continuations")
        # Continuations are appended right after the prompt, so they should start with a space.
        probes.append({"prompt": vals[0].strip(), "positive": " " + vals[1].strip(), "negative": " " + vals[2].strip()})
    lexicon = {k: sorted({w.strip().lower() for w in (d.get("lexicon") or {}).get(k) or [] if w and w.strip()}) for k in ("positive", "negative")}
    out = {
        "name": name,
        "title": (d.get("title") or name).strip(),
        "description": (d.get("description") or "").strip(),
        "groups": groups,
        "lexicon": {k: v for k, v in lexicon.items() if v},
        "probes": probes,
        "judge": {"question": d["judge"]["question"].strip()} if (d.get("judge") or {}).get("question", "").strip() else {},
    }
    qs = [q.strip() for q in d.get("questions") or [] if q and q.strip()]
    if qs:
        if len(qs) <= N_DISCOVERY_QUESTIONS:
            raise ValueError(f"custom questions need more than {N_DISCOVERY_QUESTIONS} (the first {N_DISCOVERY_QUESTIONS} are for screening, the rest for sweeps)")
        out["questions"] = qs
    evals = []
    for e in d.get("evals") or []:
        items = [
            {k: str(it[k]) for k in ("prompt", "positive", "negative")}
            for it in e.get("items") or []
            if all(str(it.get(k) or "").strip() for k in ("prompt", "positive", "negative"))
        ]
        if not e.get("name") or not items:
            raise ValueError("each eval set needs a name and at least one item with a prompt and two answers")
        evals.append({**{k: e[k] for k in ("name", "source", "direction", "description") if e.get(k)}, "items": items})
    if evals:
        out["evals"] = evals
    return out


def save(d: dict, new: bool = False) -> Pack:
    """Save a pack as the next version. ``new`` refuses to overwrite an existing pack of the same name."""
    d = validate(d)
    try:
        old = get(d["name"])
    except KeyError:
        old = None
    if old and new:
        raise FileExistsError(f"a pack named {d['name']!r} already exists")
    path = config.user_packs_dir() / f"{d['name']}.yaml"
    if old:
        src = path if path.exists() else config.BUILTIN_PACKS_DIR / f"{d['name']}.yaml"
        hist = config.user_packs_dir() / "_history" / d["name"]
        hist.mkdir(parents=True, exist_ok=True)
        (hist / f"v{old.version}.yaml").write_text(src.read_text())
    # Past every version on record, so a revert-then-edit never reuses a number already in history.
    d["version"] = max([old.version if old else 0] + [h["version"] for h in history(d["name"])]) + 1
    d["updated"] = time.strftime("%Y-%m-%d %H:%M")
    ordered = {k: d[k] for k in _KEY_ORDER if k in d and d[k] not in ({}, [], "")}
    for k in ("name", "title", "version", "groups"):
        ordered.setdefault(k, d[k])
    path.write_text(yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True, width=100))
    return get(d["name"])


def history(name: str) -> list[dict]:
    """Earlier versions of a pack, newest first."""
    hist = config.user_packs_dir() / "_history" / name
    out = []
    for path in hist.glob("v*.yaml") if hist.exists() else []:
        d = yaml.safe_load(path.read_text())
        out.append({"version": int(d.get("version") or path.stem[1:]), "updated": str(d.get("updated") or ""), "title": d.get("title", name)})
    return sorted(out, key=lambda h: -h["version"])


def get_version(name: str, version: int) -> dict:
    current = get(name)
    if version == current.version:
        return current.to_dict()
    path = config.user_packs_dir() / "_history" / name / f"v{version}.yaml"
    if not path.exists():
        raise KeyError(f"{name} has no version {version}")
    p = _load(path, builtin=False)
    p.version = version
    return p.to_dict()


def delete(name: str) -> None:
    """Remove a user pack (its last version stays in history). For an edited built-in this reverts to the shipped version."""
    path = config.user_packs_dir() / f"{name}.yaml"
    if not path.exists():
        raise KeyError(f"{name} is built in and has no edits to remove")
    hist = config.user_packs_dir() / "_history" / name
    hist.mkdir(parents=True, exist_ok=True)
    (hist / f"v{_load(path, builtin=False).version}.yaml").write_text(path.read_text())  # keep it in history
    path.unlink()


# ------------------------------------------------------------------ examples
def _persona_replies(lab: Lab, pack: Pack, group: str, persona: str | None, progress=None) -> list[dict]:
    """Generate (and cache) the unsteered model's replies under ``persona``."""
    cache_path = lab.artifact(f"packs/{pack.name}/{group}.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    key = {"persona": persona, "questions": pack.discovery_questions}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("key") == key:
            return cached["replies"]
    # Unsteered, so all questions can go through mlx-lm's batched generator at once.
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    prompts = [
        lab.chat_ids(([{"role": "system", "content": persona}] if persona else []) + [{"role": "user", "content": q}])
        for q in pack.discovery_questions
    ]
    if progress:
        progress(f"generating {group} replies", 0, 1)
    with lab.lock:
        lab.set_rows(None)
        mx.random.seed(0)
        texts = batch_generate(lab.model, lab.tokenizer, prompts, max_tokens=120, sampler=make_sampler(temp=0.7, top_p=0.95)).texts
    replies = [{"question": q, "reply": t.strip()} for q, t in zip(pack.discovery_questions, texts)]
    if progress:
        progress(f"generating {group} replies", 1, 1)
    cache_path.write_text(json.dumps({"key": key, "replies": replies}, indent=2))
    return replies


def reply_example(lab: Lab, question: str, reply: str) -> Example:
    """Chat with no system prompt; only the assistant reply tokens are counted."""
    prefix = lab.chat_ids([{"role": "user", "content": question}])
    reply_ids = lab.tokenizer.encode(reply, add_special_tokens=False)
    return Example(prefix + reply_ids, [0] * len(prefix) + [1] * len(reply_ids), reply)


def text_example(lab: Lab, text: str) -> Example:
    ids = lab.tokenizer.encode(text)
    return Example(ids, [0] + [1] * (len(ids) - 1), text)  # skip the attention-sink first token


def group_examples(lab: Lab, pack: Pack, group: str, progress=None) -> list[Example]:
    spec = pack.groups[group]
    examples = [text_example(lab, t) for t in spec.get("texts") or []]
    if "persona" in spec:
        for r in _persona_replies(lab, pack, group, spec["persona"], progress):
            if r["reply"]:
                examples.append(reply_example(lab, r["question"], r["reply"]))
    return examples
