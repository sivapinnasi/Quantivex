"""Tests for real INT8/INT4 weight packing and unpacking."""

import torch

from quantivex.quantization.packing import pack_tensor, unpack_tensor


def test_pack_unpack_int8_and_int4() -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 64)

    # INT8: 1 byte per element
    p8, s8 = pack_tensor(w, bits=8)
    assert p8.dtype == torch.int8
    assert p8.numel() == w.numel()
    u8 = unpack_tensor(p8, s8, bits=8, shape=tuple(w.shape))
    assert u8.shape == w.shape
    assert torch.allclose(w, u8, atol=0.05)

    # INT4: 2 elements per uint8 byte -> half the elements
    p4, s4 = pack_tensor(w, bits=4)
    assert p4.dtype == torch.uint8
    assert p4.numel() == w.numel() // 2
    u4 = unpack_tensor(p4, s4, bits=4, shape=tuple(w.shape))
    assert u4.shape == w.shape
    assert torch.allclose(w, u4, atol=0.35)
