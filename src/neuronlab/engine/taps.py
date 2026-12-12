"""Module wrappers ("taps") that read and edit MLP neurons in place.

Two taps are installed per layer, without copying any weights:

* ``ResidTap`` wraps ``post_attention_layernorm`` to remember the residual
  entering the MLP (``h``).
* ``NeuronTap`` wraps ``mlp.down_proj``. It hands the neuron activations to a
  collector, applies the active ``LayerEdit``, runs the real ``down_proj`` and
  reports the residual leaving the layer (``h + mlp_out``) when asked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .interventions import LayerEdit

try:
    import mlx.nn as nn
except ImportError:  # the torch backend on Linux has no MLX; it has its own taps (engine.torch_lab)
    nn = None


class Collector(Protocol):
    def wants_act(self, layer: int) -> bool: ...
    def wants_resid(self, layer: int) -> bool: ...
    def on_act(self, layer: int, a) -> None: ...
    def on_resid(self, layer: int, r) -> None: ...


@dataclass
class TapState:
    edits: dict[int, LayerEdit] = field(default_factory=dict)
    collector: Collector | None = None
    resid_in: dict = field(default_factory=dict)


if nn is not None:

    class ResidTap(nn.Module):
        def __init__(self, inner: nn.Module, layer: int, state: TapState):
            super().__init__()
            self.inner = inner
            self._layer = layer
            self._state = state

        def __call__(self, x):
            st = self._state
            if st.collector is not None and st.collector.wants_resid(self._layer):
                st.resid_in[self._layer] = x
            return self.inner(x)


    class NeuronTap(nn.Module):
        def __init__(self, inner: nn.Module, layer: int, state: TapState):
            super().__init__()
            self.inner = inner
            self._layer = layer
            self._state = state

        def __call__(self, a):
            st = self._state
            layer = self._layer
            col = st.collector
            edit = st.edits.get(layer)
            if edit is not None:
                a = edit.apply(a)
            # Collect after the edit, so recordings show what the model actually used.
            if col is not None and col.wants_act(layer):
                col.on_act(layer, a)
            out = self.inner(a)
            if col is not None and col.wants_resid(layer):
                h = st.resid_in.pop(layer)
                col.on_resid(layer, h + out)
            return out


def install(layers: list[nn.Module], state: TapState) -> None:
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        if not hasattr(mlp, "down_proj"):
            raise TypeError(f"layer {i} has no dense mlp.down_proj (MoE models are not supported yet)")
        if not isinstance(mlp.down_proj, NeuronTap):
            mlp.down_proj = NeuronTap(mlp.down_proj, i, state)
        if not isinstance(layer.post_attention_layernorm, ResidTap):
            layer.post_attention_layernorm = ResidTap(layer.post_attention_layernorm, i, state)
