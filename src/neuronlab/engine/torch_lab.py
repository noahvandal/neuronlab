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

Generation on CUDA decodes through a static cache and a ``torch.compile``'d step (CUDA graphs): eager decoding spends
most of each step launching ~4,000 kernels from Python (27B on an H100: ~15 steps/s eager, ~33 compiled). Inside the
compiled step the taps read steering from fixed per-layer buffers that ``decoder`` refills in place, so changing doses
or rows never recompiles; a new batch size or cache length compiles once. NEURONLAB_COMPILE=0 turns this off.
"""

from __future__ import annotations

import gc
import os
import threading

import numpy as np

from .. import config
from .interventions import Intervention
from .lab import Lab
from .ops import TorchOps
from .taps import TapState


def _taps():
    import torch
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
            self._static = None  # (add, mul, clamp_mask, clamp_val) buffers while a compiled decode runs

        def forward(self, a):
            s = self._static
            if s is not None:  # compiled decode: fixed buffers, no Python-side state for the graph to depend on
                add, mul, cmask, cval = s
                return self.inner(torch.where(cmask, cval, a * mul + add))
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
        self._compiled = None
        self._static_caches: dict = {}  # (batch, max_cache_len) -> StaticCache, reused so CUDA graphs keep their addresses
        self._static_bufs: dict = {}  # batch -> per-layer steering buffers for the compiled step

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
            self._compiled = None
            self._static_caches.clear()
            self._static_bufs.clear()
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

    # ------------------------------------------------------ batched decoding
    # Rows may have prompts of different lengths: they are left-padded and masked (the Gated DeltaNet layers zero
    # padded positions, and rotary attention only sees relative positions, so padding changes nothing). On CUDA the
    # batch is rounded up to one of BUCKETS so only a few CUDA graphs get compiled; prompts are read in chunks of
    # about PREFILL_TOKENS tokens and copied into the static cache, so a 64-row batch of long prompts fits in memory.
    ragged = True
    BUCKETS = (1, 4, 8, 16, 32, 48, 64)
    PREFILL_TOKENS = 32768

    @property
    def max_batch(self) -> int:
        """Largest batch: 64 rows on cards with room for it (H200 and up), 32 on an 80 GB H100 with a bf16 27B
        (64 rows peaked at 80 GB there). NEURONLAB_MAX_BATCH overrides."""
        if os.environ.get("NEURONLAB_MAX_BATCH"):
            return int(os.environ["NEURONLAB_MAX_BATCH"])
        if self.device != "cuda":
            return 64
        import torch

        free = torch.cuda.get_device_properties(0).total_memory / 1e9 - torch.cuda.memory_allocated() / 1e9
        return 64 if free >= 60 else 48 if free >= 40 else 32 if free >= 20 else 8

    @property
    def compiles(self) -> bool:
        return self.device == "cuda" and os.environ.get("NEURONLAB_COMPILE", "1") != "0"

    @property
    def _neuron_taps(self):
        return [layer.mlp.down_proj for layer in self.layers]

    def set_rows(self, rows, phase="prompt") -> None:
        for tap in self._neuron_taps:  # any new set of rows ends a compiled decode
            tap._static = None
        super().set_rows(rows, phase)

    def _bucket(self, batch: int) -> int:
        return next((b for b in self.BUCKETS if b >= batch), batch)

    def decode_cache(self, batch: int, max_len: int):
        if not self.compiles:
            return self.make_cache()
        from transformers import StaticCache

        n = max(1024, 1 << (max_len - 1).bit_length())  # powers of two: few distinct lengths, so few compiles
        key = (self._bucket(batch), n)
        cache = self._static_caches.pop(key, None)
        if cache is None:
            # Keep at most three, and drop the oldest while the new one wouldn't fit in free memory (with 4 GB spare
            # for prefill and graphs): on an 80 GB card a few long panel caches next to 27B weights don't fit.
            need = self._cache_bytes(*key) + (4 << 30)
            while self._static_caches and (len(self._static_caches) >= 3 or self._free_bytes() < need):
                self._static_caches.pop(next(iter(self._static_caches)))
                if str(self.device).startswith("cuda"):
                    import torch

                    torch.cuda.empty_cache()
            cache = StaticCache(config=self.model.config.get_text_config(), max_cache_len=n)
            cache._nl_size = key
        self._static_caches[key] = cache
        return cache

    def _cache_bytes(self, batch: int, n: int) -> int:
        """Key/value bytes a static cache of ``batch`` rows and ``n`` positions holds (full-attention layers only)."""
        c = self.model.config.get_text_config()
        types = getattr(c, "layer_types", None) or ["full_attention"] * c.num_hidden_layers
        kv = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        return sum(t == "full_attention" for t in types) * 2 * kv * hd * n * batch * self.model.dtype.itemsize

    def _free_bytes(self) -> float:
        if not str(self.device).startswith("cuda"):
            return float("inf")
        import torch

        free, _ = torch.cuda.mem_get_info(self.device)
        return free + torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)

    @staticmethod
    def _slice_edits(edits: dict, r0: int, r1: int) -> dict:
        from .interventions import LayerEdit

        cut = lambda t: None if t is None else t[r0:r1]
        return {i: LayerEdit(cut(e.add), cut(e.mul), cut(e.clamp_mask), cut(e.clamp_val), e.ops) for i, e in edits.items()}

    def prefill(self, prompts: list[list[int]], cache):
        """Read one prompt per row (any lengths) into ``cache`` with the current prompt-phase edits; returns the
        last-position logits [B, V]."""
        import torch
        from transformers import StaticCache

        B, L = len(prompts), max(len(p) for p in prompts)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        ids = torch.tensor([[pad_id] * (L - len(p)) + list(p) for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        ragged = bool((mask == 0).any())
        with self.lock:
            try:
                if not isinstance(cache, StaticCache):
                    h = self.body(input_ids=ids, attention_mask=mask if ragged else None, past_key_values=cache,
                                  use_cache=True).last_hidden_state[:, -1]
                    cache._nl_mask2d = mask if ragged else None
                    return self.model.lm_head(h).float()
                Bp, n = cache._nl_size
                self._init_static(cache, Bp)
                edits, out = self.state.edits, []
                step = max(1, self.PREFILL_TOKENS // L)
                for r0 in range(0, B, step):
                    r1 = min(B, r0 + step)
                    self.state.edits = self._slice_edits(edits, r0, r1)
                    tmp = self.make_cache()
                    h = self.body(input_ids=ids[r0:r1], attention_mask=mask[r0:r1] if ragged else None,
                                  past_key_values=tmp, use_cache=True).last_hidden_state[:, -1]
                    out.append(self.model.lm_head(h).float())
                    self._copy_rows(tmp, cache, r0, r1, L)
                    del tmp
                self.state.edits = edits
                self._fill_dummy_rows(cache, B, Bp, L)
                m = cache._nl_mask
                m.zero_()
                m[:B, 0, 0, :L] = mask.bool()
                m[B:, 0, 0, :L] = mask[:1].bool()
                cache._nl_len = L
                return torch.cat(out)
            finally:
                self.state.resid_in.clear()

    def _init_static(self, cache, Bp: int) -> None:
        """Allocate the static cache's tensors once (a one-token pass), then reset them."""
        import torch

        if getattr(cache, "_nl_ready", False):
            cache.reset()
            return
        edits, self.state.edits = self.state.edits, {}
        try:
            self.body(input_ids=torch.zeros((Bp, 1), dtype=torch.long, device=self.device), past_key_values=cache, use_cache=True)
        finally:
            self.state.edits = edits
        cache.reset()
        cache._nl_mask = torch.zeros((Bp, 1, 1, cache._nl_size[1]), dtype=torch.bool, device=self.device)
        torch._dynamo.mark_static_address(cache._nl_mask)
        cache._nl_ready = True

    @staticmethod
    def _states(layer):
        """(name, dict-or-None, tensor) for every cached tensor of a cache layer."""
        out = []
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if t is not None and t.numel():
                out.append((name, None, t))
        for name in ("conv_states", "recurrent_states"):
            for k, t in (getattr(layer, name, None) or {}).items():
                if t is not None:
                    out.append((name, k, t))
        return out

    def _copy_rows(self, src, dst, r0: int, r1: int, L: int) -> None:
        for s, d in zip(src.layers, dst.layers):
            for name, k, t in self._states(s):
                tgt = getattr(d, name) if k is None else getattr(d, name)[k]
                if k is None:
                    tgt[r0:r1, :, :L].copy_(t)
                else:
                    tgt[r0:r1].copy_(t)
                    d.has_previous_state[k] = True
            if hasattr(d, "cumulative_length"):
                d.cumulative_length.fill_(L)

    def _fill_dummy_rows(self, cache, B: int, Bp: int, L: int) -> None:
        if Bp == B:
            return
        for d in cache.layers:
            for _, _, t in self._states(d):
                t[B:Bp] = t[:1]

    def _buffers(self, batch: int):
        import torch

        bufs = self._static_bufs.get(batch)
        if bufs is None:
            while len(self._static_bufs) >= 3:
                self._static_bufs.pop(next(iter(self._static_bufs)))
            dt, shape = self.model.dtype, (batch, 1, self.d_mlp)
            bufs = []
            for _ in range(self.n_layers):
                b = (
                    torch.zeros(shape, dtype=dt, device=self.device),
                    torch.ones(shape, dtype=dt, device=self.device),
                    torch.zeros(shape, dtype=torch.bool, device=self.device),
                    torch.zeros(shape, dtype=dt, device=self.device),
                )
                for t in b:
                    torch._dynamo.mark_static_address(t)
                bufs.append(b)
            self._static_bufs[batch] = bufs
        return bufs

    def decoder(self, rows, cache):
        import torch
        from transformers import StaticCache

        B = len(rows)
        if not isinstance(cache, StaticCache):
            self.set_rows(rows, "generated")
            mask = getattr(cache, "_nl_mask2d", None)

            def eager_step(tok):
                nonlocal mask
                with self.lock:
                    if mask is not None:
                        mask = torch.cat([mask, mask.new_ones((B, 1))], dim=1)
                    out = self.model(input_ids=tok[:, None], past_key_values=cache, use_cache=True, attention_mask=mask)
                    return out.logits[:, -1, :].float()

            return eager_step

        Bp = cache._nl_size[0]
        with self.lock:
            self.set_rows(list(rows) + [[]] * (Bp - B), "generated")
            edits, self.state.edits = self.state.edits, {}
            for i, (tap, (add, mul, cmask, cval)) in enumerate(zip(self._neuron_taps, self._buffers(Bp))):
                e = edits.get(i)
                if e is None:
                    add.zero_(), mul.fill_(1), cmask.zero_()
                else:
                    add.copy_(e.add), mul.copy_(e.mul)
                    if e.clamp_mask is None:
                        cmask.zero_()
                    else:
                        cmask.copy_(e.clamp_mask), cval.copy_(e.clamp_val)
                tap._static = (add, mul, cmask, cval)
            if self._compiled is None:
                dyn = torch._dynamo.config
                for name in ("recompile_limit", "cache_size_limit"):  # one graph per (bucket, length); allow many
                    if hasattr(dyn, name):
                        setattr(dyn, name, max(getattr(dyn, name), 64))
                self._compiled = torch.compile(self.model.__call__, mode="reduce-overhead", fullgraph=False, dynamic=False)
            fn = self._compiled
        attn = {"full_attention": cache._nl_mask, "linear_attention": None}
        pos = cache._nl_len

        def step(tok):
            nonlocal pos
            with self.lock:
                if Bp > B:
                    tok = torch.cat([tok, tok[:1].expand(Bp - B)])
                cache._nl_mask[:, 0, 0, pos] = True  # the slot this token is written to
                pos += 1
                out = fn(input_ids=tok[:, None], past_key_values=cache, use_cache=True, attention_mask=attn)
                return out.logits[:B, -1, :].float()  # a copy: the CUDA graph reuses its output buffer next step

        return step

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
