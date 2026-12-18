"""Benchmark: Quantivex vs. PyTorch Dynamic INT8 vs. ONNX Runtime Dynamic INT8."""

from pathlib import Path
import tempfile
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

from quantivex import OptimizationConfig, Quantivex


def _make_mlp() -> nn.Module:
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )


def main() -> None:
    model = _make_mlp().eval()
    inputs = torch.randn(16, 256)
    with torch.no_grad():
        y_ref = model(inputs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. ONNX FP32 + ONNX Runtime Dynamic INT8
        onnx_fp32 = tmp_dir / "model.onnx"
        onnx_int8 = tmp_dir / "model_int8.onnx"
        torch.onnx.export(model, inputs, str(onnx_fp32), opset_version=14, dynamo=False)
        quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
        ort_kb = onnx_int8.stat().st_size / 1024

        sess = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        y_ort = torch.from_numpy(sess.run(None, {in_name: inputs.numpy()})[0])
        ort_cos = float(
            torch.nn.functional.cosine_similarity(
                y_ref.flatten(), y_ort.flatten(), dim=0
            ).item()
        )

        # 2. Quantivex Mixed (25% budget)
        qx = Quantivex.from_model(model)
        profile = qx.inspect()
        res = qx.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=profile.total_fp32_bytes // 4,
                optimizer="greedy",
            ),
            calibration_data=inputs,
        )
        ev = res.evaluate(inputs)
        out_dir = res.export(tmp_dir / "quantivex_out")
        qx_kb = (out_dir / "packed_model.pt").stat().st_size / 1024

        print(f"ONNX Runtime Dynamic INT8: {ort_kb:7.1f} KB | CosSim={ort_cos:.4f}")
        print(f"Quantivex Mixed (25%):     {qx_kb:7.1f} KB | CosSim={ev.cosine_similarity:.4f}")


if __name__ == "__main__":
    main()
