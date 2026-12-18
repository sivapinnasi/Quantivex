"""Phase 2 Validation: EfficientNet-B0, TinyTransformer, 10-seed SA, and CSV exports."""

import csv
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models  # type: ignore

from quantivex import OptimizationConfig, Quantivex


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int = 512, d_model: int = 64, nhead: int = 4) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True
        )
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.embedding(x)))


def main() -> None:
    torch.manual_seed(42)
    out_root = Path("research/phase2")
    out_root.mkdir(parents=True, exist_ok=True)

    results = {
        "labelled_dataset_status": "unavailable_in_offline_sandbox (output similarity & agreement measured on fixed synthetic inputs; not labelled accuracy)",
        "architectures": {},
        "sa_10_seeds_resnet18": [],
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. EfficientNet-B0 & TinyTransformer
        img_inputs = torch.randn(4, 3, 224, 224)
        txt_inputs = torch.randint(0, 512, (8, 16))

        for name, model, inp in [
            ("EfficientNet-B0", models.efficientnet_b0(weights="DEFAULT").eval(), img_inputs),
            ("TinyTransformer", TinyTransformer().eval(), txt_inputs),
        ]:
            fp32_path = tmp_dir / f"{name}_fp32.pt"
            torch.save(model.state_dict(), fp32_path)
            fp32_bytes = fp32_path.stat().st_size

            qx = Quantivex.from_model(model)
            profile = qx.inspect()
            budget_25 = profile.total_fp32_bytes // 4

            arch_rows = []
            for label, cfg in [
                ("Uniform FP16", OptimizationConfig(allowed_precisions=["fp16"], optimizer="greedy")),
                ("Uniform INT8", OptimizationConfig(allowed_precisions=["int8"], optimizer="greedy")),
                ("Uniform INT4", OptimizationConfig(allowed_precisions=["int4"], optimizer="greedy")),
                (
                    "Mixed Greedy (25%)",
                    OptimizationConfig(
                        allowed_precisions=["fp16", "int8", "int4"],
                        memory_budget_bytes=budget_25,
                        optimizer="greedy",
                    ),
                ),
            ]:
                res = qx.optimize(config=cfg, calibration_data=inp)
                ev = res.evaluate(inp)
                exp_dir = res.export(tmp_dir / f"{name}_{label}".replace(" ", "_"))
                packed_bytes = (exp_dir / "packed_model.pt").stat().st_size
                arch_rows.append(
                    {
                        "architecture": name,
                        "configuration": label,
                        "feasible": res.is_feasible,
                        "packed_mb": round(packed_bytes / (1024**2), 3),
                        "reduction_pct": round(((fp32_bytes - packed_bytes) / fp32_bytes) * 100.0, 2),
                        "cosine_similarity": round(ev.cosine_similarity, 4),
                        "prediction_agreement": round(ev.prediction_agreement or 0.0, 2),
                        "output_mse": ev.output_mse,
                        "output_mae": ev.output_mae,
                        "latency_ms_median": round(ev.quantized_latency_ms_median, 2),
                    }
                )
            results["architectures"][name] = arch_rows

        # 2. 10-seed SA vs Greedy on ResNet-18 + Layer Precision CSV
        r18 = models.resnet18(weights="DEFAULT").eval()
        qx18 = Quantivex.from_model(r18)
        p18 = qx18.inspect()
        b18 = p18.total_fp32_bytes // 4

        res_greedy = qx18.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=b18,
                optimizer="greedy",
            ),
            calibration_data=img_inputs,
        )
        with open(out_root / "layer_precision_resnet18.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["layer_name", "assigned_precision", "bits", "storage_bytes", "estimated_distortion"])
            for lname, opt in res_greedy.policy.items():
                writer.writerow([lname, opt.name, opt.bits, opt.storage_bytes, round(opt.estimated_distortion, 6)])

        for seed in range(10):
            t0 = time.perf_counter()
            res_sa = qx18.optimize(
                config=OptimizationConfig(
                    allowed_precisions=["fp16", "int8", "int4"],
                    memory_budget_bytes=b18,
                    optimizer="simulated_annealing",
                    seed=seed,
                ),
                calibration_data=img_inputs,
            )
            dt = time.perf_counter() - t0
            ev_sa = res_sa.evaluate(img_inputs)
            exp_sa = res_sa.export(tmp_dir / f"r18_sa_{seed}")
            packed_sa = (exp_sa / "packed_model.pt").stat().st_size
            results["sa_10_seeds_resnet18"].append(
                {
                    "seed": seed,
                    "feasible": res_sa.is_feasible,
                    "packed_mb": round(packed_sa / (1024**2), 2),
                    "cosine_similarity": round(ev_sa.cosine_similarity, 4),
                    "prediction_agreement": round(ev_sa.prediction_agreement or 0.0, 2),
                    "solve_time_s": round(dt, 3),
                }
            )

    # Save JSON & summary CSV
    (out_root / "phase2_validation.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    with open(out_root / "comparison_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["architecture", "configuration", "feasible", "packed_mb", "reduction_pct", "cosine_similarity", "prediction_agreement", "latency_ms_median"])
        for arch_rows in results["architectures"].values():
            for r in arch_rows:
                writer.writerow([r["architecture"], r["configuration"], r["feasible"], r["packed_mb"], r["reduction_pct"], r["cosine_similarity"], r["prediction_agreement"], r["latency_ms_median"]])

    print("Phase 2 validation complete. Saved to research/phase2/")


if __name__ == "__main__":
    main()
