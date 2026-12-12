"""The catalog: one pass over a set of corpora that describes every neuron.

For every neuron it keeps
    * the top-K activating (document, token) positions, for example viewing;
    * mean activation and mean |activation| per corpus;
and for the atlas it keeps a *fingerprint* matrix: all neuron activations at a
random sample of token positions ([n_samples, n_layers * d_mlp], float16).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

try:
    import mlx.core as mx
except ImportError:  # the torch backend on Linux has no MLX; this module's MLX paths are then unused
    mx = None
import numpy as np
import yaml

from .. import config
from ..engine import Lab

TOP_K = 16
MAX_TOKENS = 256
SAMPLES_PER_DOC = 2


# ------------------------------------------------------------------- corpora
def corpus_specs() -> dict[str, dict]:
    specs = yaml.safe_load((config.BUILTIN_CORPORA_DIR / "corpora.yaml").read_text())["corpora"]
    local = config.home() / "corpora"
    if local.exists():
        for d in sorted(p for p in local.iterdir() if p.is_dir()):
            specs[d.name] = {"title": f"{d.name} (local)", "path": str(d), "docs": 10_000}
    return specs


def load_docs(lab: Lab, name: str, spec: dict, n_docs: int | None = None) -> list[list[int]]:
    """Token ids for up to ``n_docs`` documents of a corpus, truncated to MAX_TOKENS."""
    n = n_docs or spec.get("docs", 200)
    texts: list = []
    if "path" in spec:
        for p in sorted(Path(spec["path"]).glob("**/*.txt"))[:n]:
            texts.append(p.read_text(errors="ignore"))
    else:
        from datasets import load_dataset

        ds = load_dataset(spec["dataset"], split=spec.get("split", "train"), streaming=True)
        for row in ds:
            texts.append(row[spec.get("field", "text")])
            if len(texts) >= n:
                break
    docs = []
    for t in texts:
        if spec.get("format") == "chat":
            ids = lab.chat_ids(t, add_generation_prompt=False)
        else:
            ids = lab.tokenizer.encode(t)
        ids = ids[:MAX_TOKENS]
        if len(ids) >= 8:
            docs.append(ids)
    return docs


# ----------------------------------------------------------------- collector
class CatalogCollector:
    def __init__(self, n_layers: int, d_mlp: int, n_corpora: int):
        self.L, self.I = n_layers, d_mlp
        self.top_v = np.full((n_layers, d_mlp, TOP_K), -np.inf, dtype=np.float32)
        self.top_doc = np.full((n_layers, d_mlp, TOP_K), -1, dtype=np.int32)
        self.top_pos = np.zeros((n_layers, d_mlp, TOP_K), dtype=np.int16)
        self.c_sum = np.zeros((n_corpora, n_layers, d_mlp), dtype=np.float64)
        self.c_abs = np.zeros((n_corpora, n_layers, d_mlp), dtype=np.float64)
        self.c_count = np.zeros(n_corpora, dtype=np.float64)
        self.samples: list[np.ndarray] = []  # each [n, L*I] float16
        self.sample_meta: list[tuple[int, int]] = []  # (doc, pos)
        # per-batch state
        self.mask: mx.array | None = None
        self.doc_ids: list[int] = []
        self.corpus: int = 0
        self.sample_idx: list[tuple[int, int]] = []  # (row, pos) within batch
        self._batch_max: list = [None] * n_layers
        self._batch_arg: list = [None] * n_layers
        self._batch_sum: list = [None] * n_layers
        self._batch_abs: list = [None] * n_layers
        self._batch_samples: list = [None] * n_layers

    def wants_act(self, layer: int) -> bool:
        return True

    def wants_resid(self, layer: int) -> bool:
        return False

    def on_resid(self, layer: int, r: mx.array) -> None:
        pass

    def on_act(self, layer: int, a: mx.array) -> None:
        a = a.astype(mx.float32)
        m = self.mask  # [B, T, 1]
        masked = mx.where(m > 0, a, -1e9)
        self._batch_max[layer] = masked.max(axis=1)  # [B, I]
        self._batch_arg[layer] = masked.argmax(axis=1)  # [B, I]
        self._batch_sum[layer] = (a * m).sum(axis=(0, 1))
        self._batch_abs[layer] = (mx.abs(a) * m).sum(axis=(0, 1))
        if self.sample_idx:
            rows = mx.array([r for r, _ in self.sample_idx])
            pos = mx.array([p for _, p in self.sample_idx])
            self._batch_samples[layer] = a[rows, pos].astype(mx.float16)  # [S, I]

    def finish_batch(self) -> None:
        mx.eval(self._batch_max, self._batch_arg, self._batch_sum, self._batch_abs)
        bmax = np.stack([np.array(x) for x in self._batch_max])  # [L, B, I]
        barg = np.stack([np.array(x) for x in self._batch_arg])
        bmax = bmax.transpose(0, 2, 1)  # [L, I, B]
        barg = barg.transpose(0, 2, 1)
        docs = np.broadcast_to(np.array(self.doc_ids, dtype=np.int32), bmax.shape)
        v = np.concatenate([self.top_v, bmax], axis=2)
        d = np.concatenate([self.top_doc, docs], axis=2)
        p = np.concatenate([self.top_pos, barg.astype(np.int16)], axis=2)
        keep = np.argpartition(-v, TOP_K - 1, axis=2)[..., :TOP_K]
        self.top_v = np.take_along_axis(v, keep, axis=2)
        self.top_doc = np.take_along_axis(d, keep, axis=2)
        self.top_pos = np.take_along_axis(p, keep, axis=2)
        self.c_sum[self.corpus] += np.stack([np.array(x) for x in self._batch_sum])
        self.c_abs[self.corpus] += np.stack([np.array(x) for x in self._batch_abs])
        self.c_count[self.corpus] += float(np.array(self.mask.sum()))
        if self.sample_idx:
            mx.eval(self._batch_samples)
            self.samples.append(np.concatenate([np.array(x) for x in self._batch_samples], axis=1))
            self.sample_meta += [(self.doc_ids[r], p) for r, p in self.sample_idx]


def build_catalog(lab: Lab, corpora: dict[str, int] | None = None, batch_size: int = 4, progress=None, seed: int = 0) -> dict:
    """Run the catalog over ``corpora`` ({name: n_docs}; default: every built-in corpus)."""
    if getattr(lab, "backend", "mlx") != "mlx":
        raise NotImplementedError("the neuron catalog is MLX-only for now (NEURONLAB_BACKEND=mlx)")
    t0 = time.time()
    rng = random.Random(seed)
    specs = corpus_specs()
    corpora = corpora or {k: v.get("docs", 200) for k, v in specs.items() if "dataset" in v}
    names = list(corpora)
    all_docs: list[dict] = []
    for name in names:
        if progress:
            progress(f"loading {name}", 0, 1)
        for ids in load_docs(lab, name, specs[name], corpora[name]):
            all_docs.append({"corpus": name, "ids": ids})

    col = CatalogCollector(lab.n_layers, lab.d_mlp, len(names))
    order = sorted(range(len(all_docs)), key=lambda i: (all_docs[i]["corpus"], len(all_docs[i]["ids"])))
    batches = []
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        # keep batches within one corpus so per-corpus stats stay clean
        by_corpus: dict[str, list[int]] = {}
        for i in chunk:
            by_corpus.setdefault(all_docs[i]["corpus"], []).append(i)
        batches += list(by_corpus.values())

    for b_i, chunk in enumerate(batches):
        width = max(len(all_docs[i]["ids"]) for i in chunk)
        ids = [all_docs[i]["ids"] + [0] * (width - len(all_docs[i]["ids"])) for i in chunk]
        # Skip token 0 (attention sink: huge, uninformative activations) and padding.
        mask = [[0] + [1] * (len(all_docs[i]["ids"]) - 1) + [0] * (width - len(all_docs[i]["ids"])) for i in chunk]
        col.mask = mx.array(mask, dtype=mx.float32)[..., None]
        col.doc_ids = chunk
        col.corpus = names.index(all_docs[chunk[0]]["corpus"])
        col.sample_idx = [
            (r, rng.randrange(1, len(all_docs[i]["ids"])))
            for r, i in enumerate(chunk)
            for _ in range(SAMPLES_PER_DOC)
        ]
        lab.forward(mx.array(ids), collector=col)
        col.finish_batch()
        if progress:
            progress("reading corpora", b_i + 1, len(batches))

    out = lab.artifact("catalog")
    out.mkdir(parents=True, exist_ok=True)
    counts = np.maximum(col.c_count, 1)[:, None, None]
    np.savez(
        out / "catalog.npz",
        top_v=col.top_v.astype(np.float16),
        top_doc=col.top_doc,
        top_pos=col.top_pos,
        corpus_mean=(col.c_sum / counts).astype(np.float32),
        corpus_abs=(col.c_abs / counts).astype(np.float32),
    )
    fp = np.concatenate(col.samples, axis=0)
    np.save(out / "fingerprints.npy", fp)
    dec = lab.tokenizer.decode
    samples = []
    for doc, pos in col.sample_meta:
        ids = all_docs[doc]["ids"]
        samples.append({"doc": doc, "pos": pos, "token": dec([ids[pos]]), "context": dec(ids[max(0, pos - 12) : pos])})
    (out / "docs.json").write_text(json.dumps(all_docs))
    meta = {
        "model_id": lab.model_id,
        "model": lab.run_meta(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "corpora": names,
        "corpus_docs": {n: sum(d["corpus"] == n for d in all_docs) for n in names},
        "corpus_tokens": dict(zip(names, map(float, col.c_count))),
        "n_samples": int(fp.shape[0]),
        "top_k": TOP_K,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "samples.json").write_text(json.dumps(samples))
    return meta


class Catalog:
    """Read-side access to a built catalog."""

    def __init__(self, lab: Lab):
        self.lab = lab
        self.dir = lab.artifact("catalog")
        self.meta = json.loads((self.dir / "meta.json").read_text())
        z = np.load(self.dir / "catalog.npz")
        self.top_v, self.top_doc, self.top_pos = z["top_v"], z["top_doc"], z["top_pos"]
        self.corpus_mean, self.corpus_abs = z["corpus_mean"], z["corpus_abs"]
        self.docs = json.loads((self.dir / "docs.json").read_text())

    @staticmethod
    def exists(lab: Lab) -> bool:
        return (lab.artifact("catalog") / "meta.json").exists()

    def examples(self, layer: int, neuron: int, window: int = 20) -> list[dict]:
        """Top activating contexts with per-token activations of this neuron."""
        lab = self.lab
        order = np.argsort(-self.top_v[layer, neuron].astype(np.float32))
        picks = [(int(self.top_doc[layer, neuron, k]), int(self.top_pos[layer, neuron, k]), float(self.top_v[layer, neuron, k]))
                 for k in order if self.top_doc[layer, neuron, k] >= 0]
        if not picks:
            return []
        # Causal model: tokens after the shown window cannot change it, so don't compute them.
        seqs = [self.docs[d]["ids"][: pos + 6] for d, pos, _ in picks]
        acts = trace_neuron(lab, seqs, layer, neuron)
        dec = lab.tokenizer.decode
        out = []
        for (d, pos, v), ids, a in zip(picks, seqs, acts):
            lo, hi = max(1, pos - window), min(len(ids), pos + 6)
            out.append({
                "corpus": self.docs[d]["corpus"],
                "max": v,
                "tokens": [dec([t]) for t in ids[lo:hi]],
                "acts": [float(x) for x in a[lo:hi]],
                "peak": pos - lo,
            })
        return out

    def corpus_profile(self, layer: int, neuron: int) -> list[dict]:
        return [
            {"corpus": c, "mean": float(self.corpus_mean[i, layer, neuron]), "mean_abs": float(self.corpus_abs[i, layer, neuron])}
            for i, c in enumerate(self.meta["corpora"])
        ]


class _StopForward(Exception):
    """Raised once the traced layer has run; MLX is lazy, so later layers are never computed."""


class _TraceCollector:
    def __init__(self, layer: int, neuron: int):
        self.layer, self.neuron = layer, neuron
        self.out: mx.array | None = None

    def wants_act(self, layer: int) -> bool:
        return layer == self.layer

    def wants_resid(self, layer: int) -> bool:
        return False

    def on_act(self, layer: int, a: mx.array) -> None:
        self.out = a[..., self.neuron].astype(mx.float32)
        raise _StopForward

    def on_resid(self, layer: int, r: mx.array) -> None:
        pass


def trace_neuron(lab: Lab, seqs: list[list[int]], layer: int, neuron: int) -> list[np.ndarray]:
    """Per-token activation of one neuron on each sequence (no interventions)."""
    if getattr(lab, "backend", "mlx") != "mlx":
        raise NotImplementedError("neuron traces are MLX-only for now (NEURONLAB_BACKEND=mlx)")
    width = max(len(s) for s in seqs)
    ids = mx.array([s + [0] * (width - len(s)) for s in seqs])
    col = _TraceCollector(layer, neuron)
    with lab.lock:
        lab.set_rows(None)
        try:
            lab.forward(ids, collector=col)
        except _StopForward:
            pass
        arr = np.array(col.out)
    return [arr[i, : len(s)] for i, s in enumerate(seqs)]
