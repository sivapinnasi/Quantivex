"""04. Advanced Usage: Classical Baselines vs. OJANVU Planck 2 Quantum/Hybrid Solver.

This script demonstrates how to:
  1. Run classical baselines ("greedy", "simulated_annealing", "exact") on a model.
  2. Optionally run the same problem on OJANVU Planck 2 ("planck2") using an API key
     passed via OptimizationConfig(api_key=...) or the OJANVU_API_KEY env variable.
"""

import os
import torch
import torch.nn as nn
from quantivex import OptimizationConfig, Quantivex


def main() -> None:
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(32, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    inputs = torch.randn(16, 32)

    qx = Quantivex.from_model(model)
    profile = qx.inspect()
    budget = profile.total_fp32_bytes // 4

    # 1. Run all classical baselines
    for opt in ("greedy", "simulated_annealing", "exact"):
        res = qx.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=budget,
                optimizer=opt,
                seed=42,
            )
        )
        ev = res.evaluate(inputs)
        print(f"[{opt}] feasible={res.is_feasible}, size={res.total_bytes/1024:.1f} KB, MSE={ev.output_mse:.6e}")

    # 2. Run on OJANVU Planck 2 if OJANVU_API_KEY is set (or pass api_key="..." directly)
    api_key = os.environ.get("OJANVU_API_KEY")
    if api_key:
        res_q = qx.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=budget,
                optimizer="planck2",
                api_key=api_key,
            )
        )
        ev_q = res_q.evaluate(inputs)
        print(f"[planck2] feasible={res_q.is_feasible}, size={res_q.total_bytes/1024:.1f} KB, MSE={ev_q.output_mse:.6e}")
    else:
        print("\nSkipping Planck 2 live run (set OJANVU_API_KEY or pass api_key='...' to enable).")


if __name__ == "__main__":
    main()
