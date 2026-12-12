"""Generation with a different intervention set on every batch row.

Usually all rows share the same prompt: a baseline vs steered comparison, or a
sweep of many (neuron, dose) cells on one prompt. Rows may also each have their
own prompt as long as all prompts are the same length (``generate_many`` groups
prompts by length). Conversations that persist go through ``Slot`` instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from .interventions import Intervention
from .lab import Lab


@dataclass
class GenConfig:
    max_tokens: int = 200
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int | None = 0


@dataclass
class RowEvent:
    row: int
    delta: str  # newly decoded text
    done: bool


def _eos_ids(lab: Lab) -> set[int]:
    extra = getattr(lab.tokenizer, "eos_token_ids", None) or []
    ids = {extra} if isinstance(extra, int) else set(extra)
    if lab.tokenizer.eos_token_id is not None:
        ids.add(lab.tokenizer.eos_token_id)
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = lab.tokenizer.convert_tokens_to_ids(tok) if hasattr(lab.tokenizer, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0:
            ids.add(tid)
    return ids


def stream_rows(
    lab: Lab,
    prompt_ids: list[int] | list[list[int]],
    rows: list[list[Intervention]],
    cfg: GenConfig = GenConfig(),
    stream: bool = True,
) -> Iterator[list[RowEvent]]:
    """Generate one continuation per row; yields the new text for each row per step. ``prompt_ids`` is one prompt
    for every row, or one prompt per row (equal lengths unless ``lab.ragged``). With ``stream=False`` text is decoded
    once at the end instead of after every token."""
    batch = len(rows)
    per_row = bool(prompt_ids) and isinstance(prompt_ids[0], list)
    prompts = prompt_ids if per_row else [prompt_ids] * batch
    if len(prompts) != batch:
        raise ValueError("per-row prompts must be one per row")
    if len({len(p) for p in prompts}) != 1 and not getattr(lab, "ragged", False):
        raise ValueError("per-row prompts must all be the same length on this backend")
    ops = lab.ops
    sampler = ops.sampler(cfg.temperature, cfg.top_p)
    eos = _eos_ids(lab)
    with lab.lock:
        if cfg.seed is not None:
            ops.seed(cfg.seed)
        cache = lab.decode_cache(batch, max(len(p) for p in prompts) + cfg.max_tokens)
        try:
            lab.set_rows(rows, "prompt")
            # Only the last position's logits are needed; the rest would cost width x length x vocabulary of memory.
            logits = lab.prefill(prompts, cache)
            step = lab.decoder(rows, cache)
            out_ids: list[list[int]] = [[] for _ in range(batch)]
            texts = [""] * batch
            done = [False] * batch
            for _ in range(cfg.max_tokens):
                tok = sampler(logits)
                tok_list = tok.tolist()
                events = []
                for b, t in enumerate(tok_list):
                    if done[b]:
                        continue
                    if t in eos:
                        done[b] = True
                        events.append(RowEvent(b, "" if stream else lab.tokenizer.decode(out_ids[b]), True))
                        continue
                    out_ids[b].append(t)
                    if not stream:
                        continue
                    text = lab.tokenizer.decode(out_ids[b])
                    # Hold back a trailing replacement char: a multi-byte character is mid-decode.
                    if text.endswith("�"):
                        continue
                    events.append(RowEvent(b, text[len(texts[b]) :], False))
                    texts[b] = text
                if events:
                    yield events
                if all(done):
                    break
                logits = step(tok)
            final = [RowEvent(b, lab.tokenizer.decode(out_ids[b])[len(texts[b]) :], True) for b in range(batch) if not done[b]]
            if final:
                yield final
        finally:
            lab.set_rows(None)


def generate_rows(
    lab: Lab,
    prompt_ids: list[int] | list[list[int]],
    rows: list[list[Intervention]],
    cfg: GenConfig = GenConfig(),
) -> list[str]:
    texts = [""] * len(rows)
    for events in stream_rows(lab, prompt_ids, rows, cfg, stream=False):
        for ev in events:
            texts[ev.row] += ev.delta
    return texts


def generate_many(
    lab: Lab,
    prompts: list[list[int]],
    rows: list[list[Intervention]],
    cfg: GenConfig = GenConfig(),
) -> list[str]:
    """One continuation per (prompt, interventions) pair. Prompts of equal length run as one batch."""
    texts = [""] * len(rows)
    groups: list[list[int]] = []
    if getattr(lab, "ragged", False):  # one batch of mixed lengths, up to the backend's largest batch
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        groups = [order[i : i + lab.max_batch] for i in range(0, len(order), lab.max_batch)]
    else:
        by_len: dict[int, list[int]] = {}
        for i, p in enumerate(prompts):
            by_len.setdefault(len(p), []).append(i)
        groups = list(by_len.values())
    for idx in groups:
        out = generate_rows(lab, [prompts[i] for i in idx], [rows[i] for i in idx], cfg)
        for i, t in zip(idx, out):
            texts[i] = t
    return texts


@dataclass
class Slot:
    """One conversation with its own cache and steering, sharing the Lab's single model.

    This is the "cache swap": many slots (future agents) take turns on one set of
    weights. Each keeps the token ids its cache has consumed, so a new turn only
    prefills the new tokens.
    """

    lab: Lab
    interventions: list[Intervention] = field(default_factory=list)
    system: str | None = None
    messages: list[dict] = field(default_factory=list)
    _cache: list | None = None
    _consumed: list[int] = field(default_factory=list)

    def reset(self) -> None:
        self.messages.clear()
        self._cache = None
        self._consumed = []

    def _history(self) -> list[dict]:
        sys = [{"role": "system", "content": self.system}] if self.system else []
        return sys + self.messages

    def stream_reply(self, user: str, cfg: GenConfig = GenConfig()) -> Iterator[str]:
        lab = self.lab
        self.messages.append({"role": "user", "content": user})
        ids = lab.chat_ids(self._history())
        rows = [self.interventions]
        ops = lab.ops
        sampler = ops.sampler(cfg.temperature, cfg.top_p)
        eos = _eos_ids(lab)
        with lab.lock:
            # Reuse the cache only if what it consumed is a prefix of the new prompt.
            n = len(self._consumed)
            if self._cache is None or ids[:n] != self._consumed or n >= len(ids):
                self._cache, self._consumed, n = lab.make_cache(), [], 0
            try:
                lab.set_rows(rows, "prompt")
                logits = lab.forward_last(ops.tensor([ids[n:]]), [len(ids) - n - 1], cache=self._cache)
                self._consumed = list(ids)
                lab.set_rows(rows, "generated")
                out: list[int] = []
                shown = ""
                for _ in range(cfg.max_tokens):
                    t = sampler(logits).item()
                    if t in eos:
                        break
                    out.append(t)
                    self._consumed.append(t)
                    text = lab.tokenizer.decode(out)
                    if not text.endswith("�"):
                        yield text[len(shown) :]
                        shown = text
                    logits = lab.forward(ops.tensor([[t]]), cache=self._cache)[:, -1, :]
            finally:
                lab.set_rows(None)
        reply = lab.tokenizer.decode(out)
        self.messages.append({"role": "assistant", "content": reply})
        # The chat template re-renders the reply (plus end tokens) next turn, so the
        # consumed ids may diverge there; the prefix check above handles that.
