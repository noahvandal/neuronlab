"""The few array operations the rest of neuronlab needs, for each backend (MLX or PyTorch).

Code outside the engine works on whatever arrays the Lab returns (logits, activations) through ``lab.ops``, so the
same screen, bench, grade, agents and generation code runs on either backend.
"""

from __future__ import annotations

import numpy as np


class MLXOps:
    name = "mlx"

    def __init__(self):
        import mlx.core as mx

        self.mx = mx

    def tensor(self, x, dtype: str | None = None):
        mx = self.mx
        return mx.array(x, dtype=getattr(mx, "bool_" if dtype == "bool" else dtype)) if dtype else mx.array(x)

    def f32(self, x):
        return x.astype(self.mx.float32)

    def like(self, x, ref):
        return x.astype(ref.dtype)

    def numpy(self, x) -> np.ndarray:
        return np.array(x)

    def eval(self, *xs) -> None:
        self.mx.eval(*xs)

    def zeros(self, *shape):
        return self.mx.zeros(shape, dtype=self.mx.float32)

    def sum(self, x, axis):
        return x.sum(axis=axis)

    def abs(self, x):
        return self.mx.abs(x)

    def where(self, c, a, b):
        return self.mx.where(c, a, b)

    def exp(self, x):
        return self.mx.exp(x)

    def norm(self, x, axis=None):
        return self.mx.linalg.norm(x, axis=axis)

    def logsumexp(self, x, axis=-1, keepdims=True):
        return self.mx.logsumexp(x, axis=axis, keepdims=keepdims)

    def log_softmax(self, x, axis=-1):
        return x - self.mx.logsumexp(x, axis=axis, keepdims=True)

    def softmax(self, x, axis=-1):
        return self.mx.softmax(x, axis=axis)

    def take_along_axis(self, x, idx, axis):
        return self.mx.take_along_axis(x, idx, axis=axis)

    def concatenate(self, xs, axis=0):
        return self.mx.concatenate(xs, axis=axis)

    def broadcast_to(self, x, shape):
        return self.mx.broadcast_to(x, shape)

    def repeat(self, x, n, axis):
        return self.mx.repeat(x, n, axis=axis)

    def seed(self, s: int) -> None:
        self.mx.random.seed(s)

    def sampler(self, temp: float, top_p: float):
        from mlx_lm.sample_utils import make_sampler

        return make_sampler(temp=temp, top_p=top_p)


class TorchOps:
    name = "torch"

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(0)

    def tensor(self, x, dtype: str | None = None):
        t = self.torch
        if dtype is None:
            dtype = "float32" if np.asarray(x).dtype.kind == "f" else "int64"
        return t.as_tensor(np.asarray(x), dtype=getattr(t, dtype), device=self.device)

    def f32(self, x):
        return x.float()

    def like(self, x, ref):
        return x.to(ref.dtype)

    def numpy(self, x) -> np.ndarray:
        if isinstance(x, (list, tuple)):
            return np.array([self.numpy(v) for v in x])
        return x.detach().float().cpu().numpy() if x.dtype.is_floating_point else x.detach().cpu().numpy()

    def eval(self, *xs) -> None:
        pass  # eager

    def zeros(self, *shape):
        return self.torch.zeros(shape, dtype=self.torch.float32, device=self.device)

    def sum(self, x, axis):
        return x.sum(dim=axis)

    def abs(self, x):
        return x.abs()

    def where(self, c, a, b):
        t = self.torch
        a = a if isinstance(a, t.Tensor) else t.tensor(a, dtype=b.dtype if isinstance(b, t.Tensor) else None, device=c.device)
        b = b if isinstance(b, t.Tensor) else t.tensor(b, dtype=a.dtype, device=c.device)
        return t.where(c, a, b)

    def exp(self, x):
        return x.exp()

    def norm(self, x, axis=None):
        return self.torch.linalg.norm(x, dim=axis)

    def logsumexp(self, x, axis=-1, keepdims=True):
        return self.torch.logsumexp(x, dim=axis, keepdim=keepdims)

    def log_softmax(self, x, axis=-1):
        return self.torch.log_softmax(x, dim=axis)

    def softmax(self, x, axis=-1):
        return self.torch.softmax(x, dim=axis)

    def take_along_axis(self, x, idx, axis):
        return self.torch.take_along_dim(x, idx, dim=axis)

    def concatenate(self, xs, axis=0):
        return self.torch.cat(list(xs), dim=axis)

    def broadcast_to(self, x, shape):
        return x.expand(*shape)

    def repeat(self, x, n, axis):
        return x.repeat_interleave(n, dim=axis)

    def seed(self, s: int) -> None:
        self.gen.manual_seed(s)

    def sampler(self, temp: float, top_p: float):
        """Same rule as mlx-lm's make_sampler: greedy at temp 0, else top-p (nucleus) sampling at ``temp``."""
        t = self.torch
        gen = self.gen

        def sample(logits):
            logits = logits.float()
            if temp == 0:
                return logits.argmax(dim=-1)
            probs = t.softmax(logits / temp, dim=-1)
            if 0 < top_p < 1:
                sp, si = probs.sort(dim=-1, descending=True)
                keep = sp.cumsum(dim=-1) - sp < top_p  # always keeps the top token
                sp = sp * keep
                pick = t.multinomial(sp / sp.sum(dim=-1, keepdim=True), 1, generator=gen)
                return si.gather(-1, pick).squeeze(-1)
            return t.multinomial(probs, 1, generator=gen).squeeze(-1)

        return sample
