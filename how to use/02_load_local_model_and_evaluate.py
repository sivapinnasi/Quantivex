"""02. Intermediate Usage: Load from Disk, Evaluate, Export, and Run Inference.

This script shows how to:
  1. Load a saved PyTorch model (.pt) from disk using Quantivex.from_pretrained().
  2. Evaluate the quantized model's output MSE and median/p95 latency.
  3. Export quantized_model.pt, packed_model.pt, JSON manifests, and report.html.
  4. Reload the quantized weights from disk and run inference.
"""

import tempfile
from pathlib import Path
import torch
import torch.nn as nn
from quantivex import OptimizationConfig, Quantivex


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model_path = tmp_dir / "my_model.pt"
        torch.save(build_model(), model_path)

        # Step 1: Load a PyTorch model directly from a file path on your device
        qx = Quantivex.from_pretrained(model_path)
        profile = qx.inspect()

        # Step 2: Optimize and quantize
        result = qx.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=profile.total_fp32_bytes // 4,
                optimizer="greedy",
            )
        )

        # Step 3: Evaluate quality (MSE) and latency against the original model
        sample_inputs = torch.randn(16, 64)
        eval_report = result.evaluate(sample_inputs)
        print(f"Output MSE: {eval_report.output_mse:.6e}")
        print(f"Median latency: {eval_report.quantized_latency_ms_median:.3f} ms")
        print(f"p95 latency:    {eval_report.quantized_latency_ms_p95:.3f} ms")

        # Step 4: Export all artifacts (weights, packed weights, JSON, HTML)
        out_dir = result.export(tmp_dir / "quantivex-output")
        print(f"Exported artifacts to: {out_dir}")

        # Step 5: Reload quantized weights for production inference
        inference_model = build_model()
        inference_model.load_state_dict(
            torch.load(out_dir / "quantized_model.pt", weights_only=True)
        )
        inference_model.eval()
        with torch.no_grad():
            preds = inference_model(sample_inputs[:1])
        print("Inference output shape:", preds.shape)


if __name__ == "__main__":
    main()
