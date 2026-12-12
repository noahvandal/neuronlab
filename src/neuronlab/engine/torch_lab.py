"""The PyTorch backend: the same Lab, on CUDA through Hugging Face transformers.

Select it with NEURONLAB_BACKEND=torch (cloud/modal_app.py does this for the torch image). It loads upstream
checkpoints (Qwen/Qwen3.5-4B, Qwen/Qwen3.8-27B, Qwen/Qwen3.8-27B-FP8, ...) and puts the same two taps on every layer
as the MLX backend, as module wrappers:

* ``ResidTap`` around ``post_attention_layernorm`` remembers the residual entering the MLP (``h``).
* ``NeuronTap`` around ``mlp.down_proj`` applies the active edit to the neuron activations (its input), hands them to
  a collector, runs the real ``down_proj`` and reports the residual leaving the layer (``h + mlp_out``).

Doses, calibration, published norms and recipes mean exactly what they mean on MLX (engine/interventions.py). The Gated
DeltaNet layers run on flash-linear-attention's Triton kernels when that package is installed (the torch extra), and
attention on PyTorch's SDPA (FlashAttention on recent GPUs).
"""

from __future__ import annotations

import gc
import threading

import numpy as np

from .. import config
from .interventions import Intervention
from .lab import Lab
from .ops import TorchOps
from .taps import TapState


def _taps():
    import torch.nn as nn

    class ResidTap(nn.Module):
        def __init__(self, inner, layer: int, state: TapState):
            super().__init__()
            self.inner = inner
            self._layer = layer
            self._state = state

        def forward(self, x):
            st = self._state
            if st.collector is not None and st.collector.wants_resid(self._layer):
                st.resid_in[self._layer] = x
            return self.inner(x)

    class NeuronTap(nn.Module):
        def __init__(self, inner, layer: int, state: TapState):
            super().__init__()
            self.inner = inner
            self._layer = layer
            self._state = state

        def forward(self, a):
            st = self._state
            layer = self._layer
            col = st.collector
            edit = st.edits.get(layer)
            if edit is not None:
                a = edit.apply(a)
            if col is not None and col.wants_act(layer):
                col.on_act(layer, a)
            out = self.inner(a)
            if col is not None and col.wants_resid(layer):
                h = st.resid_in.pop(layer)
                col.on_resid(layer, h + out)
            return out

    return ResidTap, NeuronTap


class TorchLab(Lab):
    """Lab on PyTorch/CUDA. Same public interface as the MLX Lab; arrays it returns are torch tensors."""

    backend = "torch"

    def __init__(self, model_id: str = config.DEFAULT_MODEL, device: str | None = None):
        import torch

        self.model_id = model_id
        self.lock = threading.RLock()
        self.model = None
        self.tokenizer = None
        self.state = TapState()
        self._colnorms = None
        self._resid_median = None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ops = TorchOps(self.device)

    # ------------------------------------------------------------------ loading
    def load(self) -> TorchLab:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with self.lock:
            if self.model is None:
                torch.set_grad_enabled(False)
                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, dtype=dtype, device_map=self.device, attn_implementation="sdpa"
                ).eval()
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                ResidTap, NeuronTap = _taps()
                for i, layer in enumerate(self.layers):
                    if not hasattr(layer.mlp, "down_proj"):
                        raise TypeError(f"layer {i} has no dense mlp.down_proj (MoE models are not supported yet)")
                    if not isinstance(layer.mlp.down_proj, NeuronTap):
                        layer.mlp.down_proj = NeuronTap(layer.mlp.down_proj, i, self.state)
                    if not isinstance(layer.post_attention_layernorm, ResidTap):
                        layer.post_attention_layernorm = ResidTap(layer.post_attention_layernorm, i, self.state)
                self._shape = tuple(self.down_matrix(0).shape)
        return self

    @property
    def text_model(self):
        return self.model

    @property
    def body(self):
        """The decoder stack (embeddings, layers, final norm) without the LM head."""
        m = self.model.model
        return getattr(m, "language_model", m)

    @property
    def layers(self):
        return self.body.layers

    @property
    def quantization(self) -> str:
        lin = self.layers[0].mlp.down_proj
        lin = getattr(lin, "inner", lin)
        dt = str(lin.weight.dtype).replace("torch.", "")
        return "fp8" if "float8" in dt else dt

    def switch(self, model_id: str) -> TorchLab:
        import torch

        with self.lock:
            if model_id == self.model_id and self.model is not None:
                return self
            self.model = self.tokenizer = None
            self.state = TapState()
            self._colnorms = self._resid_median = None
            for attr in ("_base_model", "_shape"):
                self.__dict__.pop(attr, None)
            gc.collect()
            torch.cuda.empty_cache()
            self.model_id = model_id
            return self.load()

    # ----------------------------------------------------------------- weights
    def down_matrix(self, layer: int):
        """W_down for ``layer`` as [d_model, d_mlp] float32 (block-FP8 checkpoints are dequantized)."""
        lin = self.layers[layer].mlp.down_proj
        lin = getattr(lin, "inner", lin)
        w = lin.weight
        if w.dtype.is_floating_point and w.element_size() >= 2:
            return w.float()
        scale = getattr(lin, "weight_scale_inv", None)
        if scale is None:
            scale = getattr(lin, "weight_scale", None)
        if scale is None:
            raise TypeError(f"don't know how to dequantize {type(lin).__name__} weights ({w.dtype})")
        out_f, in_f = w.shape
        bo, bi = -(-out_f // scale.shape[0]), -(-in_f // scale.shape[1])
        s = scale.float().repeat_interleave(bo, 0).repeat_interleave(bi, 1)[:out_f, :in_f]
        return w.float() * s

    def down_column(self, layer: int, neuron: int) -> np.ndarray:
        return self.down_matrix(layer)[:, neuron].cpu().numpy()

    @property
    def colnorms(self) -> np.ndarray:
        if self._colnorms is None:
            import torch

            path = self.artifact("colnorms.npy")
            if path.exists():
                self._colnorms = np.load(path)
            else:
                with self.lock:
                    self._colnorms = np.stack(
                        [torch.linalg.norm(self.down_matrix(i), dim=0).cpu().numpy() for i in range(self.n_layers)]
                    )
                np.save(path, self._colnorms)
        return self._colnorms

    # ----------------------------------------------------------------- running
    def forward(self, tokens, cache=None, collector=None):
        """Logits [B, T, V] for ``tokens`` [B, T] (a torch LongTensor) with the current edits."""
        with self.lock:
            self.state.collector = collector
            try:
                out = self.model(input_ids=tokens, past_key_values=cache, use_cache=cache is not None)
                return out.logits
            finally:
                self.state.collector = None
                self.state.resid_in.clear()

    def forward_last(self, tokens, positions: list[int], cache=None):
        """Logits [B, V] at one position per row; only those positions go through the LM head."""
        import torch

        with self.lock:
            try:
                h = self.model.model(input_ids=tokens, past_key_values=cache, use_cache=cache is not None).last_hidden_state
                h = h[torch.arange(len(positions), device=h.device), torch.as_tensor(positions, device=h.device)]
                return self.model.lm_head(h)
            finally:
                self.state.resid_in.clear()

    def make_cache(self):
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config.get_text_config())

    def prefix_cache(self, ids: list[int], rows: list[list[Intervention]]):
        cache = self.make_cache()
        with self.lock:
            try:
                self.set_rows(rows)
                self.forward(self.ops.tensor([ids]), cache=cache)
            finally:
                self.set_rows(None)
        return cache

    def replicate_cache(self, prefix, b: int):
        import copy

        import torch

        out = copy.deepcopy(prefix)
        # Every cache layer type (attention KV and the linear-attention conv/recurrent states) can reorder its batch;
        # picking row 0 b times copies the prefix to every row.
        out.reorder_cache(torch.zeros(b, dtype=torch.long, device=self.device))
        return out

    def batch_generate(self, prompts: list[list[int]], max_tokens: int, temperature: float, top_p: float, seed: int = 0) -> list[str]:
        from .generate import GenConfig, generate_many

        return generate_many(self, prompts, [[] for _ in prompts], GenConfig(max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed))

    def logit_lens(self, vec: np.ndarray, k: int = 12) -> dict:
        """Tokens a residual-space direction promotes and suppresses (final norm, then the unembedding)."""
        import torch

        with self.lock:
            v = torch.as_tensor(vec, dtype=torch.float32, device=self.device)[None, None]
            v = self.body.norm(v.to(self.model.lm_head.weight.dtype))
            logits = self.model.lm_head(v)[0, 0].float().cpu().numpy()
        order = np.argsort(logits)
        dec = self.tokenizer.decode
        return {
            "promote": [(dec([int(i)]), float(logits[i])) for i in order[::-1][:k]],
            "suppress": [(dec([int(i)]), float(logits[i])) for i in order[:k]],
        }
