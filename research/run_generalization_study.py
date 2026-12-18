"""Post-repair generalization study: ResNet-18 & MobileNetV2, multi-seed SA, and multi-budget QUBO."""

import json
from pathlib import Path
import tempfile
import numpy as np
import torch
import torchvision.models as models  # type: ignore

from quantivex import OptimizationConfig, Quantivex


def _eval_config(qx: Quantivex, cfg: OptimizationConfig, inputs: torch.Tensor, fp32_bytes: int, tmp_dir: Path, tag: str) -> dict:
    res = qx.optimize(config=cfg, calibration_data=inputs)
    ev = res.evaluate(inputs)
    out_dir = res.export(tmp_dir / tag)
    packed_bytes = (out_dir / "packed_model.pt").stat().st_size
    return {
        "tag": tag,
        "optimizer": cfg.optimizer,
        "feasible": res.is_feasible,
        "packed_mb": round(packed_bytes / (1024**2), 2),
        "reduction_pct": round(((fp32_bytes - packed_bytes) / fp32_bytes) * 100.0, 2),
        "cosine_similarity": round(ev.cosine_similarity, 4),
        "prediction_agreement": round(ev.prediction_agreement or 0.0, 2),
        "latency_ms_median": round(ev.quantized_latency_ms_median, 2),
    }


def main() -> None:
    torch.manual_seed(42)
    inputs = torch.randn(8, 3, 224, 224)
    report_data = {"architectures": {}, "budget_sweep_resnet18": []}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        for arch_name, builder in [
            ("ResNet-18", lambda: models.resnet18(weights="DEFAULT")),
            ("MobileNetV2", lambda: models.mobilenet_v2(weights="DEFAULT")),
        ]:
            model = builder()
            model.eval()
            fp32_path = tmp_dir / f"{arch_name}_fp32.pt"
            torch.save(model.state_dict(), fp32_path)
            fp32_bytes = fp32_path.stat().st_size

            qx = Quantivex.from_model(model)
            profile = qx.inspect()
            budget_25 = profile.total_fp32_bytes // 4

            arch_results = []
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
                r = _eval_config(qx, cfg, inputs, fp32_bytes, tmp_dir, f"{arch_name}_{label}".replace(" ", "_"))
                r["name"] = label
                arch_results.append(r)

            # 5-seed Simulated Annealing
            sa_sims = []
            sa_sizes = []
            for seed in range(5):
                r = _eval_config(
                    qx,
                    OptimizationConfig(
                        allowed_precisions=["fp16", "int8", "int4"],
                        memory_budget_bytes=budget_25,
                        optimizer="simulated_annealing",
                        seed=seed,
                    ),
                    inputs,
                    fp32_bytes,
                    tmp_dir,
                    f"{arch_name}_SA_seed{seed}",
                )
                sa_sims.append(r["cosine_similarity"])
                sa_sizes.append(r["packed_mb"])

            arch_results.append(
                {
                    "name": "Mixed SA (5 seeds, 25%)",
                    "packed_mb_mean": round(float(np.mean(sa_sizes)), 2),
                    "cosine_similarity_mean": round(float(np.mean(sa_sims)), 4),
                    "cosine_similarity_std": round(float(np.std(sa_sims)), 4),
                    "cosine_similarity_best": round(float(np.max(sa_sims)), 4),
                }
            )
            report_data["architectures"][arch_name] = arch_results

        # Multi-budget sweep on ResNet-18 (20%, 25%, 30%, 40%, 50%)
        r18 = models.resnet18(weights="DEFAULT").eval()
        qx18 = Quantivex.from_model(r18)
        p18 = qx18.inspect()
        fp32_18 = (tmp_dir / "ResNet-18_fp32.pt").stat().st_size
        for pct in (20, 25, 30, 40, 50):
            b = int(p18.total_fp32_bytes * (pct / 100.0))
            r = _eval_config(
                qx18,
                OptimizationConfig(
                    allowed_precisions=["fp16", "int8", "int4"],
                    memory_budget_bytes=b,
                    optimizer="greedy",
                ),
                inputs,
                fp32_18,
                tmp_dir,
                f"R18_budget_{pct}",
            )
            r["budget_pct"] = pct
            report_data["budget_sweep_resnet18"].append(r)

    out_path = Path("research/results/generalization_study.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(f"Saved generalization study to {out_path}")


if __name__ == "__main__":
    main()
