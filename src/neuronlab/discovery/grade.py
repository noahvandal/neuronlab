"""Grading steered output.

Cheap, local graders that need no API key:

    judge      the *unsteered* model rates each reply 0-9 on the pack's judge
               question; the score is the expectation over the digit logits
    perplexity of the reply under the unsteered model (coherence)
    distinct2  unique bigram ratio (catches repetition loops)
    lexicon    concept words per 100 words
    probe      shift in log p(positive continuation) - log p(negative continuation)
               caused by the intervention, averaged over the pack's probes
    evals      the same margin on benchmark items; an item counts as answered the
               concept's way when the margin is positive
"""

from __future__ import annotations

import re

import mlx.core as mx
import numpy as np

from ..engine import Intervention, Lab

WORD = re.compile(r"[a-zA-Z']+")


def lexicon_rate(text: str, words: list[str]) -> float:
    toks = [w.lower() for w in WORD.findall(text)]
    if not toks:
        return 0.0
    vocab = {w.lower() for w in words}
    return 100.0 * sum(t in vocab for t in toks) / len(toks)


def distinct2(text: str) -> float:
    toks = WORD.findall(text.lower())
    pairs = list(zip(toks, toks[1:]))
    return len(set(pairs)) / len(pairs) if pairs else 1.0


def _batched_logits(lab: Lab, seqs: list[list[int]], batch_size: int = 8, progress=None):
    """Yield (index, logits[T, V]) for right-padded sequences with no interventions.

    The model lock is held per batch (while the caller reads that batch's logits), not for the whole run, so
    steering can interleave; ``progress(done, total)`` is called between batches, outside the lock."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        width = max(len(seqs[i]) for i in chunk)
        ids = mx.array([seqs[i] + [0] * (width - len(seqs[i])) for i in chunk])
        with lab.lock:
            lab.set_rows(None)
            logits = lab.forward(ids)
            for j, i in enumerate(chunk):
                yield i, logits[j, : len(seqs[i])]
        if progress:
            progress(min(start + batch_size, len(order)), len(order))


def judge(lab: Lab, questions: list[str], replies: list[str], criterion: str, progress=None) -> list[float]:
    """Expected 0-9 rating of each reply from the unsteered model."""
    digits = [lab.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    seqs = []
    for q, r in zip(questions, replies):
        prompt = (
            f"Rate a reply.\n\nQuestion: {q}\n\nReply: {r.strip()[:1500]}\n\n"
            f"{criterion} Answer with a single digit from 0 (not at all) to 9 (extremely)."
        )
        seqs.append(lab.chat_ids([{"role": "user", "content": prompt}]))
    out = [0.0] * len(seqs)
    for i, logits in _batched_logits(lab, seqs, progress=progress):
        lp = logits[-1, digits].astype(mx.float32)
        p = np.array(mx.softmax(lp))
        out[i] = float((p * np.arange(10)).sum())
    return out


def perplexity(lab: Lab, questions: list[str], replies: list[str], progress=None) -> list[float]:
    """Perplexity of each reply under the unsteered model, conditioned on its question."""
    seqs, starts = [], []
    for q, r in zip(questions, replies):
        prefix = lab.chat_ids([{"role": "user", "content": q}])
        body = lab.tokenizer.encode(r, add_special_tokens=False)
        seqs.append(prefix + body)
        starts.append(len(prefix))
    out = [float("nan")] * len(seqs)
    for i, logits in _batched_logits(lab, seqs, progress=progress):
        s = starts[i]
        if len(seqs[i]) - s < 2:
            continue
        lp = logits[s - 1 : -1].astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        tgt = mx.array(seqs[i][s:])
        nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1).mean()
        out[i] = float(mx.exp(nll))
    return out


def _continuation_logprob(lab: Lab, prompt_ids: list[int], cont_ids: list[int], rows: list[list[Intervention]]) -> np.ndarray:
    """Sum log p(cont | prompt) for each row, with prompt/generated scopes honored."""
    batch = len(rows)
    cache = lab.make_cache()
    lab.set_rows(rows, "prompt")
    first = lab.forward(mx.array([prompt_ids] * batch), cache=cache)[:, -1:, :]
    lab.set_rows(rows, "generated")
    rest = lab.forward(mx.array([cont_ids[:-1]] * batch), cache=cache) if len(cont_ids) > 1 else None
    logits = first if rest is None else mx.concatenate([first, rest], axis=1)
    lp = logits.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    tgt = mx.broadcast_to(mx.array(cont_ids)[None, :, None], (batch, len(cont_ids), 1))
    return np.array(mx.take_along_axis(lp, tgt, axis=-1).sum(axis=(1, 2)))


def item_margins(lab: Lab, items: list[dict], rows: list[list[Intervention]]) -> np.ndarray:
    """log p(positive) - log p(negative) for every row and item: [rows, items]. The lock is held per item."""
    out = np.zeros((len(rows), len(items)))
    enc = lambda s: lab.tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    for k, p in enumerate(items):
        with lab.lock:
            try:
                prompt = lab.chat_ids([{"role": "user", "content": p["prompt"]}])
                out[:, k] = _continuation_logprob(lab, prompt, enc(p["positive"]), rows) - _continuation_logprob(lab, prompt, enc(p["negative"]), rows)
            finally:
                lab.set_rows(None)
    return out


def probe_margins(lab: Lab, probes: list[dict], rows: list[list[Intervention]]) -> np.ndarray:
    """Mean over probes of log p(positive) - log p(negative), per row."""
    if not probes:
        return np.zeros(len(rows))
    return item_margins(lab, probes, rows).mean(axis=1)
