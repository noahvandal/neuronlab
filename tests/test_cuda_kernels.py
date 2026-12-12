"""The CUDA kernel can only run on an NVIDIA GPU (cloud/modal_app.py::check tests it there); here, check it stays out
of the way on Apple silicon and that the masked and unmasked sources differ only where they should."""

import mlx.core as mx
import pytest

from neuronlab.engine import cuda_kernels


@pytest.mark.skipif(not mx.metal.is_available(), reason="Apple silicon only")
def test_install_is_a_no_op_on_metal():
    assert cuda_kernels.install() is False
    from mlx_lm.models import gated_delta, qwen3_5

    assert qwen3_5.gated_delta_update is gated_delta.gated_delta_update


def test_sources_reference_mask_only_when_masked():
    plain = cuda_kernels._SOURCE.replace("MASK_EXPR", "true")
    assert "mask[" not in plain and "MASK_EXPR" in cuda_kernels._SOURCE
