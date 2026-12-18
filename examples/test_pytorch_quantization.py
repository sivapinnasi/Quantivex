"""End-to-end PyTorch model quantization, evaluation, export, and reload test."""

import torch
import torch.nn as nn
from quantivex import OptimizationConfig, Quantivex


def _get_model_and_input():
    try:
        import torchvision.models as models  # type: ignore

        print("Loading torchvision ResNet-18...")
        model = models.resnet18(weights="DEFAULT")
        sample_input = torch.randn(1, 3, 224, 224)
        return model, sample_input, lambda: models.resnet18(weights=None)
    except Exception:
        print("torchvision not found; using a 4-layer PyTorch CNN...")

        def make_cnn():
            return nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(32, 10),
            )

        return make_cnn(), torch.randn(4, 3, 32, 32), make_cnn


def main() -> None:
    model, sample_input, builder = _get_model_and_input()

    # 1. Inspect
    qx = Quantivex.from_model(model)
    profile = qx.inspect()
    print(profile.summary())

    # 2. Optimize & quantize (target 25% of FP32 size)
    res = qx.optimize(
        config=OptimizationConfig(
            allowed_precisions=["fp16", "int8", "int4"],
            memory_budget_bytes=profile.total_fp32_bytes // 4,
            optimizer="simulated_annealing",
            seed=42,
        )
    )
    print("\n" + res.summary())

    # 3. Evaluate MSE & latency
    ev = res.evaluate(sample_input)
    print(f"\nOutput MSE: {ev.output_mse:.6e}")
    print(f"Median latency: {ev.quantized_latency_ms_median:.3f} ms")

    # 4. Export quantized_model.pt, packed_model.pt, JSON, and report.html
    out_dir = res.export("quantivex-pytorch-output")
    fp32_kb = (out_dir / "quantized_model.pt").stat().st_size / 1024
    packed_kb = (out_dir / "packed_model.pt").stat().st_size / 1024
    print(f"\nExported to {out_dir}:")
    print(f"  quantized_model.pt: {fp32_kb:.1f} KB")
    print(f"  packed_model.pt:    {packed_kb:.1f} KB")

    # 5. Reload quantized_model.pt and run inference
    loaded = builder()
    loaded.load_state_dict(
        torch.load(out_dir / "quantized_model.pt", weights_only=True)
    )
    loaded.eval()
    with torch.no_grad():
        out = loaded(sample_input)
    print("Reloaded quantized model output shape:", out.shape)


if __name__ == "__main__":
    main()
