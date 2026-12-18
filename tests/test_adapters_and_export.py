"""Tests for packed export, ONNX detection, and adapter registry."""

import torch
import torch.nn as nn

from quantivex import OptimizationConfig, Quantivex
from quantivex.quantization.adapters import get_adapter, list_adapters, register_adapter


def test_packed_export_is_smaller(tmp_path) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 16))
    qx = Quantivex.from_model(model)
    res = qx.optimize(
        config=OptimizationConfig(
            allowed_precisions=["int4"],
            optimizer="greedy",
        )
    )
    out_dir = res.export(tmp_path / "packed-run")
    fp32_size = (out_dir / "quantized_model.pt").stat().st_size
    packed_size = (out_dir / "packed_model.pt").stat().st_size
    assert packed_size < fp32_size


def test_adapter_registry_and_onnx_detection(tmp_path) -> None:
    adapters = list_adapters()
    for builtin in ("torchao", "bitsandbytes", "autogptq", "autoawq", "onnxruntime"):
        assert builtin in adapters

    register_adapter("dummy_gptq", lambda model: model)
    assert "dummy_gptq" in list_adapters()
    assert callable(get_adapter("dummy_gptq"))

    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"")
    qx = Quantivex.from_pretrained(onnx_path)
    assert qx.framework == "onnx"
