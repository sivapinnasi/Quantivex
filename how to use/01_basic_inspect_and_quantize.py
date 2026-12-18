"""01. Basic Usage: Inspect, Optimize, and Quantize a PyTorch Model.

This script demonstrates the simplest end-to-end Quantivex workflow:
  1. Define a PyTorch nn.Module.
  2. Inspect its quantizable layers and FP32 memory footprint.
  3. Run mixed-precision optimization (simulated annealing) under a 25% memory budget.
  4. Print the resulting per-layer precision policy.
"""

import torch
import torch.nn as nn
from quantivex import OptimizationConfig, Quantivex


def main() -> None:
    # Step 1: Create a standard PyTorch model
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

    # Step 2: Wrap the model with Quantivex and inspect its layers
    qx = Quantivex.from_model(model)
    profile = qx.inspect()
    print(profile.summary())

    # Step 3: Optimize mixed-precision allocation (target: 25% of FP32 size)
    memory_budget = profile.total_fp32_bytes // 4
    result = qx.optimize(
        config=OptimizationConfig(
            allowed_precisions=["fp16", "int8", "int4"],
            memory_budget_bytes=memory_budget,
            optimizer="simulated_annealing",
            seed=42,
        )
    )

    # Step 4: View the selected precision for each layer
    print("\n" + result.summary())


if __name__ == "__main__":
    main()
