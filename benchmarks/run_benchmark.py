"""Benchmark Quantivex classical solvers on a multi-layer PyTorch model."""

import time
import torch
import torch.nn as nn

from quantivex import OptimizationConfig, Quantivex


def main() -> None:
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    inputs = torch.randn(32, 128)

    qx = Quantivex.from_model(model)
    profile = qx.inspect()
    budget = profile.total_fp32_bytes // 4  # Target ~75% storage reduction

    print(profile.summary())
    print(f"\nTarget memory budget: {budget / 1024:.1f} KB (25% of FP32)\n")
    print(
        f"{'Optimizer':<22} {'Feasible':<10} {'Size (KB)':<12} "
        f"{'Output MSE':<14} {'Latency Med (ms)':<18} {'Solve Time (s)':<14}"
    )
    print("-" * 92)

    for opt in ("greedy", "simulated_annealing", "exact"):
        t0 = time.perf_counter()
        res = qx.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=budget,
                optimizer=opt,
                seed=42,
            )
        )
        solve_s = time.perf_counter() - t0
        ev = res.evaluate(inputs)
        print(
            f"{opt:<22} {str(res.is_feasible):<10} {res.total_bytes / 1024:<12.1f} "
            f"{ev.output_mse:<14.6e} {ev.quantized_latency_ms_median:<18.3f} {solve_s:<14.3f}"
        )


if __name__ == "__main__":
    main()
