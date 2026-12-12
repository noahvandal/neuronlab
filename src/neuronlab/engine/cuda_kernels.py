"""A CUDA kernel for the Gated DeltaNet recurrence, so Qwen3.5-family models run fast on NVIDIA GPUs.

mlx-lm ships this recurrence (used by the linear-attention layers of Qwen3.5, 3.6 and 3.8) only as a Metal kernel.
Off Apple silicon it falls back to a Python loop over tokens, which is far too slow for prompt prefill. ``install()``
swaps in a CUDA port of mlx-lm's unpacked kernel when MLX is running on CUDA, after checking it against mlx-lm's own
reference implementation on random inputs. If the check fails, nothing is patched and the slow path stays in place.
"""

from __future__ import annotations

import logging

import mlx.core as mx

log = logging.getLogger(__name__)

# One warp per (batch*value-head, value row). Lane i holds Dk/32 entries of that state row; the two dot products over
# Dk are warp reductions. Mirrors mlx_lm.models.gated_delta._make_gated_delta_kernel (scalar gate).
_SOURCE = """
    const int dk_idx = threadIdx.x;
    const int dv_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.z * blockDim.z + threadIdx.z;
    if (dv_idx >= Dv || n >= B * Hv) return;
    const int TT = T[0];
    const int b_idx = n / Hv;
    const int hv_idx = n % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;

    const InT* q_ = q + (size_t)b_idx * TT * Hk * Dk + hk_idx * Dk;
    const InT* k_ = k + (size_t)b_idx * TT * Hk * Dk + hk_idx * Dk;
    const InT* v_ = v + (size_t)b_idx * TT * Hv * Dv + hv_idx * Dv;
    InT* y_ = y + (size_t)b_idx * TT * Hv * Dv + hv_idx * Dv;
    const float* g_ = g + (size_t)b_idx * TT * Hv;
    const InT* beta_ = beta + (size_t)b_idx * TT * Hv;

    const StT* i_state = state_in + ((size_t)n * Dv + dv_idx) * Dk;
    StT* o_state = state_out + ((size_t)n * Dv + dv_idx) * Dk;

    float st[n_per_t];
    for (int i = 0; i < n_per_t; ++i) st[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);

    for (int t = 0; t < TT; ++t) {
      bool on = MASK_EXPR;
      if (on) {
        const float gt = g_[hv_idx];
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          st[i] *= gt;
          kv_mem += st[i] * static_cast<float>(k_[n_per_t * dk_idx + i]);
        }
        for (int o = 16; o > 0; o >>= 1) kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, o);
        const float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
        float out = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          st[i] += static_cast<float>(k_[n_per_t * dk_idx + i]) * delta;
          out += st[i] * static_cast<float>(q_[n_per_t * dk_idx + i]);
        }
        for (int o = 16; o > 0; o >>= 1) out += __shfl_xor_sync(0xffffffff, out, o);
        if (dk_idx == 0) y_[dv_idx] = static_cast<InT>(out);
      } else if (dk_idx == 0) {
        y_[dv_idx] = static_cast<InT>(0.0f);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * dk_idx + i] = static_cast<StT>(st[i]);
"""

_kernels: dict[bool, object] = {}


def _kernel(has_mask: bool):
    if has_mask not in _kernels:
        inputs = ["q", "k", "v", "g", "beta", "state_in", "T"] + (["mask"] if has_mask else [])
        _kernels[has_mask] = mx.fast.cuda_kernel(
            name="neuronlab_gated_delta" + ("_mask" if has_mask else ""),
            input_names=inputs,
            output_names=["y", "state_out"],
            source=_SOURCE.replace("MASK_EXPR", "static_cast<bool>(mask[b_idx * TT + t])" if has_mask else "true"),
        )
    return _kernels[has_mask]


def gated_delta_cuda(q, k, v, g, beta, state, mask=None):
    """Same contract as mlx_lm.models.gated_delta.gated_delta_kernel, for a scalar gate g [B, T, Hv]."""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    has_mask = mask is not None
    inputs = [q, k, v, g.astype(mx.float32), beta.astype(q.dtype), state, mx.array([T], dtype=mx.int32)]
    if has_mask:
        inputs.append(mask.astype(mx.bool_))
    rows = 4
    return _kernel(has_mask)(
        inputs=inputs,
        template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("B", B)],
        grid=(32, (Dv + rows - 1) // rows * rows, B * Hv),
        threadgroup=(32, rows, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )


def _make_update(gd):
    """gated_delta_update with the CUDA kernel in place of the Metal one (same signature as mlx-lm's)."""

    def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *, use_kernel=True, lower_bound=None,
                           allow_neg_eigval=False):
        beta = mx.sigmoid(b)
        if allow_neg_eigval:
            beta = beta * 2.0
        g = gd.compute_g(A_log, a, dt_bias) if lower_bound is None else gd.compute_lower_bound_g(A_log, a, dt_bias, lower_bound)
        if state is None:
            B, _, _, _ = q.shape
            Hv, Dv = v.shape[-2:]
            state = mx.zeros((B, Hv, Dv, q.shape[-1]), dtype=mx.float32)
        Dk = k.shape[-1]
        if not use_kernel or g.ndim != 3 or Dk % 32 != 0 or Dk < 32:
            return gd.gated_delta_ops(q, k, v, g, beta, state, mask)
        return gated_delta_cuda(q, k, v, g, beta, state, mask)

    return gated_delta_update


def self_test() -> float:
    """Max abs difference between the CUDA kernel and mlx-lm's reference loop on random inputs (masked and not).

    At masked (padding) positions the reference still emits an output while the kernels (Metal and this one) write 0;
    both leave the state untouched there. So outputs are compared at unmasked positions only, states everywhere.
    """
    from mlx_lm.models import gated_delta as gd

    mx.random.seed(0)
    B, T, Hk, Hv, Dk, Dv = 2, 9, 2, 4, 128, 64
    q, k = (mx.random.normal((B, T, Hk, Dk)).astype(mx.bfloat16) * 0.1 for _ in range(2))
    v = mx.random.normal((B, T, Hv, Dv)).astype(mx.bfloat16)
    g = mx.random.uniform(0.5, 1.0, (B, T, Hv))
    beta = mx.random.uniform(0.0, 1.0, (B, T, Hv)).astype(mx.bfloat16)
    state = mx.random.normal((B, Hv, Dv, Dk)) * 0.1
    mask = mx.array([[True] * T, [False] * 3 + [True] * (T - 3)])
    worst = 0.0
    for m in (None, mask):
        y0, s0 = gd.gated_delta_ops(q, k, v, g, beta, state, m)
        y1, s1 = gated_delta_cuda(q, k, v, g, beta, state, m)
        dy = mx.abs(y0.astype(mx.float32) - y1.astype(mx.float32))
        if m is not None:
            dy = dy * m[:, :, None, None]
        worst = max(worst, float(dy.max()), float(mx.abs(s0 - s1).max()))
    return worst


_installed = False


def install() -> bool:
    """Patch mlx-lm's Qwen3.5/Qwen3-Next models to use the CUDA kernel. No-op off CUDA; True if patched."""
    global _installed
    if _installed:
        return True
    if mx.metal.is_available() or not mx.cuda.is_available():
        return False
    from mlx_lm.models import gated_delta as gd

    try:
        err = self_test()
    except Exception as e:  # the JIT compile failed: keep mlx-lm's (slow) fallback
        log.warning("CUDA gated-delta kernel unavailable (%s); using mlx-lm's slow fallback", e)
        return False
    if not err < 2e-2:
        log.warning("CUDA gated-delta kernel disagrees with the reference (max diff %.3g); not using it", err)
        return False
    update = _make_update(gd)
    import importlib

    for name in ("qwen3_5", "qwen3_next"):
        try:
            importlib.import_module(f"mlx_lm.models.{name}").gated_delta_update = update
        except ImportError:
            pass
    _installed = True
    log.info("using the CUDA gated-delta kernel (self-test max diff %.2g)", err)
    return True
