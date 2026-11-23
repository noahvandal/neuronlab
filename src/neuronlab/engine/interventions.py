"""Neuron interventions and their compilation into per-layer tensors.

A neuron is one coordinate of an MLP's intermediate activation, the input to
``down_proj``. Every intervention edits that coordinate before ``down_proj``
projects it back into the residual stream along column ``W_down[:, n]``.

Modes:
    add    a[n] += delta. With units="normalized" (the lyra recipe),
           delta = dose * median(||resid leaving layer L||) / ||W_down[:, n]||,
           so dose 1 writes a vector as large as a typical residual.
           With units="raw", delta = dose.
    clamp  a[n] = dose (raw activation value), as in Kazemi et al.
    scale  a[n] *= dose.
    zero   a[n] = 0 (ablation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import mlx.core as mx

Mode = Literal["add", "clamp", "scale", "zero"]
Units = Literal["normalized", "raw"]
Scope = Literal["all", "prompt", "generated"]
Phase = Literal["prompt", "generated"]

MODES = ("add", "clamp", "scale", "zero")
SCOPES = ("all", "prompt", "generated")


@dataclass
class Intervention:
    layer: int
    neuron: int
    dose: float = 1.0
    mode: Mode = "add"
    units: Units = "normalized"
    tokens: Scope = "all"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {MODES}")
        if self.tokens not in SCOPES:
            raise ValueError(f"unknown token scope {self.tokens!r}; expected one of {SCOPES}")
        if self.units not in ("normalized", "raw"):
            raise ValueError(f"unknown units {self.units!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Intervention:
        return cls(
            layer=int(d["layer"]),
            neuron=int(d["neuron"]),
            dose=float(d.get("dose", 1.0)),
            mode=d.get("mode", "add"),
            units=d.get("units", "normalized"),
            tokens=d.get("tokens", "all"),
        )


@dataclass
class LayerEdit:
    """Dense per-row edit for one layer: a <- where(clamp_mask, clamp_val, a * mul + add)."""

    add: mx.array  # [B, 1, I]
    mul: mx.array  # [B, 1, I]
    clamp_mask: mx.array | None  # [B, 1, I] bool
    clamp_val: mx.array | None  # [B, 1, I]

    def apply(self, a: mx.array) -> mx.array:
        out = a * self.mul.astype(a.dtype) + self.add.astype(a.dtype)
        if self.clamp_mask is not None:
            out = mx.where(self.clamp_mask, self.clamp_val.astype(a.dtype), out)
        return out


def _active(iv: Intervention, phase: Phase) -> bool:
    return iv.tokens == "all" or iv.tokens == phase


def compile_rows(
    rows: list[list[Intervention]],
    phase: Phase,
    d_mlp: int,
    raw_delta,
) -> dict[int, LayerEdit]:
    """Turn one intervention list per batch row into dense LayerEdits for ``phase``.

    ``raw_delta(iv)`` converts an ``add`` intervention into activation units.
    Rows with no interventions are left untouched, so a baseline and a steered
    model can share one batch.
    """
    import numpy as np

    batch = len(rows)
    per_layer: dict[int, list[tuple[int, Intervention]]] = {}
    for b, row in enumerate(rows):
        for iv in row:
            if _active(iv, phase):
                per_layer.setdefault(iv.layer, []).append((b, iv))

    edits: dict[int, LayerEdit] = {}
    for layer, items in per_layer.items():
        add = np.zeros((batch, 1, d_mlp), dtype=np.float32)
        mul = np.ones((batch, 1, d_mlp), dtype=np.float32)
        cmask = np.zeros((batch, 1, d_mlp), dtype=bool)
        cval = np.zeros((batch, 1, d_mlp), dtype=np.float32)
        for b, iv in items:
            if not 0 <= iv.neuron < d_mlp:
                raise ValueError(f"neuron {iv.neuron} out of range for d_mlp={d_mlp}")
            if iv.mode == "add":
                add[b, 0, iv.neuron] += raw_delta(iv)
            elif iv.mode == "scale":
                mul[b, 0, iv.neuron] *= iv.dose
            elif iv.mode == "zero":
                cmask[b, 0, iv.neuron] = True
                cval[b, 0, iv.neuron] = 0.0
            elif iv.mode == "clamp":
                cmask[b, 0, iv.neuron] = True
                cval[b, 0, iv.neuron] = iv.dose
        has_clamp = bool(cmask.any())
        edits[layer] = LayerEdit(
            add=mx.array(add),
            mul=mx.array(mul),
            clamp_mask=mx.array(cmask) if has_clamp else None,
            clamp_val=mx.array(cval) if has_clamp else None,
        )
    return edits
