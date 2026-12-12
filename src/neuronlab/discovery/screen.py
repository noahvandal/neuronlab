"""Screen every neuron against a concept pack using forward passes only.

For each group, accumulate per-neuron activation moments over the counted
tokens, plus the mean residual leaving each layer. Then score every neuron:

    effect   Cohen's d of activation, positive vs neutral
    spec     mean|a| on positive / mean|a| on neutral (occcat's specificity)
    align    cos(W_down[:, n], concept direction at layer L), where the concept
             direction is mean resid(positive) - mean resid(neutral)
    score    effect * align. Positive means the neuron fires more on the concept
             *and* writes toward it, so adding to it should steer toward the
             concept. Suggested dose sign is sign(align).
"""

from __future__ import annotations

import json
import time

import numpy as np

from ..engine import Lab
from .packs import Example, Pack, group_examples


class StatsCollector:
    """Per-neuron moments and mean residual over masked tokens, for every layer."""

    def __init__(self, n_layers: int, d_mlp: int, d_model: int, ops=None):
        if ops is None:
            from ..engine.ops import MLXOps

            ops = MLXOps()
        self.ops = ops
        z = ops.zeros
        self.s1 = [z(d_mlp) for _ in range(n_layers)]
        self.s2 = [z(d_mlp) for _ in range(n_layers)]
        self.sabs = [z(d_mlp) for _ in range(n_layers)]
        self.resid = [z(d_model) for _ in range(n_layers)]
        self.count = 0.0
        self.mask = None  # [B, T, 1]

    def wants_act(self, layer: int) -> bool:
        return True

    def wants_resid(self, layer: int) -> bool:
        return True

    def on_act(self, layer: int, a) -> None:
        ops = self.ops
        a = ops.f32(a) * self.mask
        self.s1[layer] = self.s1[layer] + ops.sum(a, (0, 1))
        self.s2[layer] = self.s2[layer] + ops.sum(a * a, (0, 1))
        self.sabs[layer] = self.sabs[layer] + ops.sum(ops.abs(a), (0, 1))

    def on_resid(self, layer: int, r) -> None:
        ops = self.ops
        self.resid[layer] = self.resid[layer] + ops.sum(ops.f32(r) * self.mask, (0, 1))

    def run(self, lab: Lab, examples: list[Example], batch_size: int = 4, progress=None, label: str = "") -> None:
        # Sort by length so batches pad little; pad on the right (causal, padding is masked out).
        order = sorted(range(len(examples)), key=lambda i: len(examples[i].ids))
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start : start + batch_size]]
            width = max(len(e.ids) for e in chunk)
            ids = [e.ids + [0] * (width - len(e.ids)) for e in chunk]
            mask = [e.mask + [0] * (width - len(e.mask)) for e in chunk]
            self.mask = self.ops.tensor(mask, "float32")[..., None]
            self.count += float(sum(sum(m) for m in mask))
            lab.forward(self.ops.tensor(ids), collector=self)
            self.ops.eval(self.s1, self.s2, self.sabs, self.resid)
            if progress:
                progress(f"reading {label}", min(start + batch_size, len(order)), len(order))

    def moments(self) -> dict[str, np.ndarray]:
        n = max(self.count, 1.0)
        np_ = self.ops.numpy
        mean = np.stack([np_(x) for x in self.s1]) / n
        sq = np.stack([np_(x) for x in self.s2]) / n
        return {
            "mean": mean,
            "var": np.maximum(sq - mean**2, 0.0),
            "mean_abs": np.stack([np_(x) for x in self.sabs]) / n,
            "resid": np.stack([np_(x) for x in self.resid]) / n,
            "count": np.array(self.count),
        }


def collect_group(lab: Lab, pack: Pack, group: str, progress=None) -> dict[str, np.ndarray]:
    examples = group_examples(lab, pack, group, progress)
    col = StatsCollector(lab.n_layers, lab.d_mlp, lab.d_model, lab.ops)
    col.run(lab, examples, progress=progress, label=group)
    return col.moments()


def _concept_alignment(lab: Lab, direction: np.ndarray) -> np.ndarray:
    """cos(W_down[:, n], direction[L]) for every neuron: [n_layers, d_mlp]."""
    out = np.zeros((lab.n_layers, lab.d_mlp), dtype=np.float32)
    with lab.lock:
        for layer in range(lab.n_layers):
            u = lab.ops.tensor(direction[layer], "float32")
            u = u / (lab.ops.norm(u) + 1e-8)
            proj = u[None] @ lab.down_matrix(layer)  # [1, d_mlp]
            out[layer] = lab.ops.numpy(proj[0]) / (lab.colnorms[layer] + 1e-8)
    return out


def score(lab: Lab, pos: dict, neu: dict, neg: dict | None = None) -> dict[str, np.ndarray]:
    pooled = np.sqrt((pos["var"] + neu["var"]) / 2 + 1e-6)
    effect = (pos["mean"] - neu["mean"]) / pooled
    spec = pos["mean_abs"] / (neu["mean_abs"] + 1e-4)
    direction = pos["resid"] - neu["resid"]
    align = _concept_alignment(lab, direction)
    out = {
        "effect": effect.astype(np.float32),
        "spec": spec.astype(np.float32),
        "align": align,
        "score": (effect * align).astype(np.float32),
        "direction_norm": np.linalg.norm(direction, axis=-1).astype(np.float32),
    }
    if neg is not None:
        pooled_n = np.sqrt((pos["var"] + neg["var"]) / 2 + 1e-6)
        out["effect_vs_negative"] = ((pos["mean"] - neg["mean"]) / pooled_n).astype(np.float32)
    return out


def top_candidates(scores: dict[str, np.ndarray], k: int = 50, per_layer: int | None = None, key: str = "score") -> list[dict]:
    s = scores[key]
    flat = s.reshape(-1)
    d_mlp = s.shape[1]
    if per_layer:
        idx = np.concatenate([np.argsort(-s[l])[:per_layer] + l * d_mlp for l in range(s.shape[0])])
        idx = idx[np.argsort(-flat[idx])][:k]
    else:
        idx = np.argsort(-flat)[:k]
    rows = []
    for i in idx:
        layer, n = divmod(int(i), d_mlp)
        rows.append({
            "layer": layer,
            "neuron": n,
            "score": float(scores["score"][layer, n]),
            "effect": float(scores["effect"][layer, n]),
            "spec": float(scores["spec"][layer, n]),
            "align": float(scores["align"][layer, n]),
            "sign": 1 if scores["align"][layer, n] >= 0 else -1,
        })
    return rows


def run_screen(lab: Lab, pack: Pack, progress=None) -> dict:
    """Screen all neurons against ``pack``; saves arrays and a summary, returns the summary."""
    t0 = time.time()
    groups = {g: collect_group(lab, pack, g, progress) for g in pack.groups}
    scores = score(lab, groups["positive"], groups["neutral"], groups.get("negative"))
    out_dir = lab.artifact(f"screens/{pack.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "scores.npz", **scores)
    summary = {
        "pack": pack.name,
        "pack_version": pack.version,
        "pack_screen_key": pack.screen_key,
        "model_id": lab.model_id,
        "model": lab.run_meta(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "tokens": {g: float(m["count"]) for g, m in groups.items()},
        "top": top_candidates(scores, k=100),
        "top_per_layer": top_candidates(scores, k=96, per_layer=3),
        "layer_strength": [float(np.sort(scores["score"][l])[-20:].mean()) for l in range(lab.n_layers)],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_screen(lab: Lab, pack_name: str) -> tuple[dict, dict[str, np.ndarray]] | None:
    out_dir = lab.artifact(f"screens/{pack_name}")
    if not (out_dir / "summary.json").exists():
        return None
    summary = json.loads((out_dir / "summary.json").read_text())
    scores = dict(np.load(out_dir / "scores.npz"))
    return summary, scores
