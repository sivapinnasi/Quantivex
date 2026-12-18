"""Example: Quantize a PyTorch model, export it, load it back, and run inference."""

import torch
import torch.nn as nn
from quantivex import OptimizationConfig, Quantivex


def _make_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def main() -> None:
    # 1. Build, optimize, and export
    model = _make_model()
    qx = Quantivex.from_model(model)
    profile = qx.inspect()
    res = qx.optimize(
        config=OptimizationConfig(
            allowed_precisions=["fp16", "int8", "int4"],
            memory_budget_bytes=profile.total_fp32_bytes // 4,
            optimizer="simulated_annealing",
            seed=42,
        )
    )
    out_dir = res.export("quantivex-output")
    print(f"Exported quantized model to: {out_dir}")

    # 2. Load the quantized weights back from disk and run inference
    loaded = _make_model()
    loaded.load_state_dict(
        torch.load(out_dir / "quantized_model.pt", weights_only=True)
    )
    loaded.eval()

    sample_input = torch.randn(1, 64)
    with torch.no_grad():
        output = loaded(sample_input)

    print("Quantized model output shape:", output.shape)
    print("Quantized model output:", output)


if __name__ == "__main__":
    main()
