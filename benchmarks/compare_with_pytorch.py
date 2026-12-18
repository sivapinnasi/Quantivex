"""Benchmark: Quantivex mixed-precision vs. PyTorch built-in dynamic INT8 quantization."""

from pathlib import Path
import tempfile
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

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. FP32 baseline
        fp32_path = tmp_dir / "fp32.pt"
        torch.save(model.state_dict(), fp32_path)
        fp32_kb = fp32_path.stat().st_size / 1024

        # 2. PyTorch built-in dynamic INT8
        pt_dyn = torch.ao.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
        pt_path = tmp_dir / "pytorch_dyn_int8.pt"
        torch.save(pt_dyn.state_dict(), pt_path)
        pt_kb = pt_path.stat().st_size / 1024
        with torch.no_grad():
            y_ref = model(inputs)
            y_pt = pt_dyn(inputs)
            pt_cos = float(
                torch.nn.functional.cosine_similarity(
                    y_ref.flatten(), y_pt.flatten(), dim=0
                ).item()
            )

        # 3. Quantivex Mixed-Precision (25% budget)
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

        print(f"FP32 Baseline:         {fp32_kb:7.1f} KB | CosSim=1.0000")
        print(f"PyTorch Dynamic INT8:  {pt_kb:7.1f} KB | CosSim={pt_cos:.4f}")
        print(f"Quantivex Mixed (25%): {qx_kb:7.1f} KB | CosSim={ev.cosine_similarity:.4f}")


if __name__ == "__main__":
    main()
