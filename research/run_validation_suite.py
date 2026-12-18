"""Research Validation Suite: Equal-Budget Mixed-Precision vs. Uniform Quantization on ResNet-18."""

import json
from pathlib import Path
import tempfile
import torch
import torchvision.models as models  # type: ignore

from quantivex import OptimizationConfig, Quantivex


def main() -> None:
    torch.manual_seed(42)
    model = models.resnet18(weights="DEFAULT")
    model.eval()
    inputs = torch.randn(8, 3, 224, 224)

    qx = Quantivex.from_model(model)
    profile = qx.inspect()
    int8_budget = profile.total_fp32_bytes // 4  # 25% of FP32

    experiments = [
        ("Uniform FP16", OptimizationConfig(allowed_precisions=["fp16"], optimizer="greedy")),
        ("Uniform INT8", OptimizationConfig(allowed_precisions=["int8"], optimizer="greedy")),
        ("Uniform INT4", OptimizationConfig(allowed_precisions=["int4"], optimizer="greedy")),
        (
            "Mixed (Greedy, 25% budget)",
            OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=int8_budget,
                optimizer="greedy",
            ),
        ),
        (
            "Mixed (SA, 25% budget)",
            OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=int8_budget,
                optimizer="simulated_annealing",
                seed=42,
            ),
        ),
    ]

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fp32_path = tmp_dir / "fp32.pt"
        torch.save(model.state_dict(), fp32_path)
        fp32_bytes = fp32_path.stat().st_size

        for label, cfg in experiments:
            res = qx.optimize(config=cfg, calibration_data=inputs)
            ev = res.evaluate(inputs)
            out_dir = res.export(tmp_dir / label.replace(" ", "_"))
            packed_bytes = (out_dir / "packed_model.pt").stat().st_size
            reduction_pct = ((fp32_bytes - packed_bytes) / fp32_bytes) * 100.0
            ratio = fp32_bytes / packed_bytes

            results.append(
                {
                    "name": label,
                    "optimizer": cfg.optimizer,
                    "feasible": res.is_feasible,
                    "fp32_bytes": fp32_bytes,
                    "packed_bytes": packed_bytes,
                    "reduction_percent": round(reduction_pct, 2),
                    "compression_ratio": round(ratio, 2),
                    "output_mse": ev.output_mse,
                    "output_mae": ev.output_mae,
                    "cosine_similarity": ev.cosine_similarity,
                    "prediction_agreement": ev.prediction_agreement,
                    "latency_ms_median": round(ev.quantized_latency_ms_median, 3),
                    "throughput_sps": round(ev.quantized_throughput_sps, 2),
                }
            )

    out_json = Path("research/results/resnet18_validation.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved validation results to {out_json}\n")
    for r in results:
        print(
            f"{r['name']:<28} | {r['packed_bytes']/1024**2:5.2f} MB "
            f"({r['reduction_percent']:5.1f}%, {r['compression_ratio']:4.2f}x) | "
            f"CosSim={r['cosine_similarity']:.4f} | Agree={r['prediction_agreement']:.2f} | "
            f"Lat={r['latency_ms_median']:.1f} ms"
        )


if __name__ == "__main__":
    main()
