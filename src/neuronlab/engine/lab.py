"""The Lab: one loaded model, shared by every slot, recipe and discovery job."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .. import config
from .interventions import Intervention, Phase, compile_rows
from .taps import Collector, TapState, install


class ResidNormCollector:
    """Records ||resid leaving layer L|| for every token (calibration)."""

    def __init__(self, n_layers: int):
        self.n_layers = n_layers
        self.norms: dict[int, list[np.ndarray]] = {i: [] for i in range(n_layers)}

    def wants_act(self, layer: int) -> bool:
        return False

    def wants_resid(self, layer: int) -> bool:
        return True

    def on_act(self, layer: int, a: mx.array) -> None:
        pass

    def on_resid(self, layer: int, r: mx.array) -> None:
        n = mx.linalg.norm(r.astype(mx.float32), axis=-1)  # [B, T]
        self.norms[layer].append(np.array(n).reshape(-1))


class Lab:
    """Owns the model, its taps, calibration and weight statistics.

    MLX is not thread-safe, so every model call goes through ``lock``.
    """

    def __init__(self, model_id: str = config.DEFAULT_MODEL):
        self.model_id = model_id
        self.lock = threading.RLock()
        self.model: nn.Module | None = None
        self.tokenizer = None
        self.state = TapState()
        self._colnorms: np.ndarray | None = None
        self._resid_median: np.ndarray | None = None

    # ------------------------------------------------------------------ loading
    def load(self) -> Lab:
        from mlx_lm import load

        with self.lock:
            if self.model is None:
                mx.set_cache_limit(int(config.CACHE_LIMIT_GB * 2**30))
                self.model, self.tokenizer = load(self.model_id)
                install(self.layers, self.state)
                self._shape = tuple(self.down_matrix(0).shape)
        return self

    @property
    def text_model(self) -> nn.Module:
        return getattr(self.model, "language_model", self.model)

    @property
    def layers(self) -> list[nn.Module]:
        return self.text_model.layers

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def d_mlp(self) -> int:
        return self._shape[1]

    @property
    def d_model(self) -> int:
        return self._shape[0]

    @property
    def base_model(self) -> str:
        """The upstream model a quantized checkpoint was made from (its model card's base_model), else model_id.

        Recipes name the upstream model (e.g. Qwen/Qwen3.5-4B), so this is what they are matched against.
        """
        if not hasattr(self, "_base_model"):
            self._base_model = self.model_id
            try:
                from huggingface_hub import snapshot_download

                # The model card isn't among the files mlx_lm downloads, so fetch it (a few KB) when it isn't cached.
                try:
                    card = Path(snapshot_download(self.model_id, allow_patterns=["README.md"], local_files_only=True)) / "README.md"
                    if not card.exists():
                        raise FileNotFoundError(card)
                except Exception:
                    card = Path(snapshot_download(self.model_id, allow_patterns=["README.md"])) / "README.md"
                if card.exists() and card.read_text().startswith("---"):
                    import yaml

                    meta = yaml.safe_load(card.read_text().split("---")[1]) or {}
                    base = meta.get("base_model")
                    self._base_model = (base[0] if isinstance(base, list) else base) or self.model_id
            except Exception:
                pass
        return self._base_model

    @property
    def quantization(self) -> str:
        """Weight precision of the loaded checkpoint, e.g. "4-bit", "8-bit" or "bf16"."""
        lin = self.layers[0].mlp.down_proj
        lin = getattr(lin, "inner", lin)  # unwrap the NeuronTap
        bits = getattr(lin, "bits", None)
        if bits:
            mode = getattr(lin, "mode", "affine")
            return f"{bits}-bit" + ("" if mode == "affine" else f" {mode}")
        return str(lin.weight.dtype).replace("mlx.core.", "")

    def run_meta(self) -> dict:
        """Which model produced a result; saved in every run (screens, sweeps, catalogs, atlases, benchmarks)."""
        return {"model_id": self.model_id, "base_model": self.base_model, "quantization": self.quantization}

    def switch(self, model_id: str) -> Lab:
        """Replace the loaded model with ``model_id`` in place (only one model is ever in memory).

        Everything cached for the old model (taps, weight statistics, calibration) is dropped; artifacts live in a
        per-model directory, so each model keeps its own screens, sweeps and catalogs.
        """
        import gc

        with self.lock:
            if model_id == self.model_id and self.model is not None:
                return self
            self.model = self.tokenizer = None
            self.state = TapState()
            self._colnorms = self._resid_median = None
            for attr in ("_base_model", "_shape"):
                self.__dict__.pop(attr, None)
            gc.collect()
            mx.clear_cache()
            self.model_id = model_id
            return self.load()

    def info(self) -> dict:
        return {
            "model_id": self.model_id,
            "base_model": self.base_model,
            "quantization": self.quantization,
            "norms": self.norms_source,
            "n_layers": self.n_layers,
            "d_mlp": self.d_mlp,
            "d_model": self.d_model,
            "n_neurons": self.n_layers * self.d_mlp,
            "calibrated": self.artifact("calibration.json").exists(),
        }

    def artifact(self, name: str) -> Path:
        return config.model_dir(self.model_id) / name

    # ----------------------------------------------------------------- weights
    @staticmethod
    def _dequant(lin: nn.Module) -> mx.array:
        if isinstance(lin, nn.QuantizedLinear):
            kwargs = {"group_size": lin.group_size, "bits": lin.bits}
            if getattr(lin, "mode", "affine") != "affine":
                kwargs["mode"] = lin.mode
            biases = lin.get("biases")
            return mx.dequantize(lin.weight, lin.scales, biases, **kwargs)
        return lin.weight

    def down_matrix(self, layer: int) -> mx.array:
        """W_down for ``layer`` as [d_model, d_mlp] float32."""
        return self._dequant(self.layers[layer].mlp.down_proj.inner).astype(mx.float32)

    def down_column(self, layer: int, neuron: int) -> np.ndarray:
        return np.array(self.down_matrix(layer)[:, neuron])

    @property
    def colnorms(self) -> np.ndarray:
        """||W_down[:, n]|| for every neuron, shape [n_layers, d_mlp]."""
        if self._colnorms is None:
            path = self.artifact("colnorms.npy")
            if path.exists():
                self._colnorms = np.load(path)
            else:
                with self.lock:
                    rows = []
                    for layer in range(self.n_layers):
                        w = self.down_matrix(layer)
                        rows.append(np.array(mx.linalg.norm(w, axis=0)))
                    self._colnorms = np.stack(rows)
                np.save(path, self._colnorms)
        return self._colnorms

    # ------------------------------------------------------------- calibration
    def _published_norms(self) -> dict | None:
        path = config.BUILTIN_NORMS_DIR / (self.base_model.replace("/", "__") + ".json")
        if os.environ.get("NEURONLAB_NORMS") == "local" or not path.exists():
            return None
        d = json.loads(path.read_text())
        return d if len(d["medians"]) == self.n_layers else None

    @property
    def norms_source(self) -> str:
        """"published" when doses use the shared per-layer medians for this model, else "local" (our own calibration)."""
        return "published" if self._published_norms() else "local"

    @property
    def resid_median(self) -> np.ndarray:
        """median(||resid leaving layer L||) per layer, shape [n_layers].

        Uses the published medians for the base model when there are any (so a dose of 1 here is a dose of 1 on
        neuronary.org and in every script that reads the same table); otherwise measures them on our calibration text.
        Set NEURONLAB_NORMS=local to always measure.
        """
        if self._resid_median is None:
            published = self._published_norms()
            path = self.artifact("calibration.json")
            if published:
                self._resid_median = np.array(published["medians"], dtype=np.float64)
            elif path.exists():
                self._resid_median = np.array(json.loads(path.read_text())["resid_median"])
            else:
                self.calibrate()
        return self._resid_median

    def calibrate(self, text: str | None = None) -> dict:
        if text is None:
            text = (config.BUILTIN_CORPORA_DIR / "calibration.txt").read_text()
        ids = self.tokenizer.encode(text)
        col = ResidNormCollector(self.n_layers)
        with self.lock:
            self.forward(mx.array([ids]), collector=col)
        medians = [float(np.median(np.concatenate(col.norms[i])[1:])) for i in range(self.n_layers)]
        result = {"resid_median": medians, "n_tokens": len(ids), "model": self.run_meta()}
        self.artifact("calibration.json").write_text(json.dumps(result, indent=2))
        self._resid_median = None  # re-resolve: published medians still win when they exist
        return result

    def raw_delta(self, iv: Intervention) -> float:
        """Activation-space delta for an ``add`` intervention."""
        if iv.units == "raw":
            return iv.dose
        return iv.dose * float(self.resid_median[iv.layer]) / float(self.colnorms[iv.layer, iv.neuron])

    # ----------------------------------------------------------------- running
    def set_rows(self, rows: list[list[Intervention]] | None, phase: Phase = "prompt") -> None:
        """Install per-row interventions for the next forward passes."""
        if not rows or not any(rows):
            self.state.edits = {}
            return
        self.state.edits = compile_rows(rows, phase, self.d_mlp, self.raw_delta)

    def forward(
        self,
        tokens: mx.array,
        cache=None,
        collector: Collector | None = None,
    ) -> mx.array:
        """Run the model on ``tokens`` [B, T] with the current edits; returns logits [B, T, V]."""
        with self.lock:
            self.state.collector = collector
            try:
                logits = self.model(tokens, cache=cache)
                mx.eval(logits)
            finally:
                self.state.collector = None
                self.state.resid_in.clear()
        return logits

    def forward_last(self, tokens: mx.array, positions: list[int], cache=None) -> mx.array:
        """Logits [B, V] at one position per row (with the current edits). Projects only those positions onto the
        vocabulary, which saves the largest matmul when just one position per row is needed."""
        tm = self.text_model
        body, args = getattr(tm, "model", None), getattr(tm, "args", None)
        with self.lock:
            if body is None or args is None or getattr(tm, "sharding_group", None) is not None:
                logits = self.forward(tokens, cache=cache)
                return mx.stack([logits[i, p] for i, p in enumerate(positions)])
            try:
                h = body(tokens, cache)
                h = h[mx.arange(len(positions)), mx.array(positions)]
                out = body.embed_tokens.as_linear(h) if getattr(args, "tie_word_embeddings", False) else tm.lm_head(h)
                mx.eval(out)
            finally:
                self.state.resid_in.clear()
        return out

    def make_cache(self):
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(self.model)

    # ---------------------------------------------------------------- text I/O
    def chat_ids(
        self, messages: list[dict], add_generation_prompt: bool = True, thinking: bool = False, tools: list[dict] | None = None
    ) -> list[int]:
        extra = {"tools": tools} if tools else {}
        try:
            out = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=add_generation_prompt, enable_thinking=thinking, **extra
            )
        except TypeError:
            out = self.tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, **extra)
        if isinstance(out, str):
            out = self.tokenizer.encode(out, add_special_tokens=False)
        return list(out)

    def logit_lens(self, vec: np.ndarray, k: int = 12) -> dict:
        """Tokens a residual-space direction promotes and suppresses (via final norm weight + unembedding)."""
        tm = self.text_model
        v = mx.array(vec, dtype=mx.float32)
        norm = getattr(tm.model, "norm", None)
        if norm is not None and "weight" in norm:
            v = v * norm.weight.astype(mx.float32)
        v = v.astype(mx.bfloat16)[None]
        with self.lock:
            if getattr(tm, "lm_head", None) is not None:
                logits = tm.lm_head(v)
            else:
                logits = tm.model.embed_tokens.as_linear(v)
            logits = np.array(logits[0].astype(mx.float32))
        order = np.argsort(logits)
        dec = self.tokenizer.decode
        return {
            "promote": [(dec([int(i)]), float(logits[i])) for i in order[::-1][:k]],
            "suppress": [(dec([int(i)]), float(logits[i])) for i in order[:k]],
        }
