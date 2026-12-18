# Quantivex Generalization & Pareto Frontier Report

This report documents the multi-architecture, multi-seed, and multi-budget experiments recorded in `research/results/generalization_study.json`.

## 1. Multi-Architecture Results (ResNet-18 & MobileNetV2)

### ResNet-18 (`44.67 MB` FP32)
| Configuration | Packed Size (MB) | Reduction (%) | Cosine Similarity | Top-1 Agreement | Median Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| `Uniform FP16` | `22.39` | `49.87%` | `1.0000` | `1.00` | `348.34` |
| `Uniform INT8` | `11.25` | `74.80%` | `0.9989` | `1.00` | `350.09` |
| `Uniform INT4` | `5.69` | `87.27%` | `0.3876` | `0.00` | `309.91` |
| `Mixed Greedy (25%)` | `10.94` | `75.52%` | `0.9978` | `1.00` | `288.98` |
| `Mixed SA (5 seeds, 25%)` | `13.15` (mean) | - | `0.9791 ± 0.0213` (best `0.9979`) | - | - |

### MobileNetV2 (`13.60 MB` FP32)
| Configuration | Packed Size (MB) | Reduction (%) | Cosine Similarity | Top-1 Agreement | Median Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| `Uniform FP16` | `6.98` | `48.65%` | `1.0000` | `1.00` | `336.22` |
| `Uniform INT8` | `3.68` | `72.98%` | `0.9965` | `1.00` | `279.58` |
| `Uniform INT4` | `2.02` | `85.15%` | `0.0336` | `0.00` | `210.33` |
| `Mixed Greedy (25%)` | `3.38` | `75.14%` | `0.9905` | `1.00` | `338.64` |
| `Mixed SA (5 seeds, 25%)` | `3.83` (mean) | - | `0.6127 ± 0.2184` (best `0.9125`) | - | - |

## 2. ResNet-18 Budget Sweep (Pareto Frontier)

| Budget Target | Packed Size (MB) | Reduction (%) | Cosine Similarity | Top-1 Agreement |
| --- | --- | --- | --- | --- |
| `20%` | `8.14` | `81.78%` | `0.9913` | `1.00` |
| `25%` | `10.94` | `75.52%` | `0.9978` | `1.00` |
| `30%` | `13.39` | `70.02%` | `0.9999` | `1.00` |
| `40%` | `17.89` | `59.94%` | `1.0000` | `1.00` |
| `50%` | `22.39` | `49.87%` | `1.0000` | `1.00` |

```mermaid
xychart-beta
    title "ResNet-18 Pareto Frontier: Cosine Similarity vs. Budget (%)"
    x-axis ["20%", "25%", "30%", "40%", "50%"]
    y-axis "Cosine Similarity" 0.98 --> 1.005
    line [0.9913, 0.9978, 0.9999, 1.0000, 1.0000]
```

## 3. Key Findings
1. **Generalization:** `Mixed Greedy (25%)` preserves **100% Top-1 agreement** (`1.00`) on both **ResNet-18** (`10.94 MB`, `CosSim=0.9978`) and **MobileNetV2** (`3.38 MB`, `CosSim=0.9905`), while being smaller on disk than `Uniform INT8` (`11.25 MB` and `3.68 MB`).
2. **20% Budget Sweet Spot:** On ResNet-18, `Mixed Greedy` at a **20% budget (`8.14 MB`, `81.78%` reduction)** still achieves `CosSim=0.9913` and `1.00` Top-1 agreement.
3. **Simulated Annealing Variance:** On larger layer counts (MobileNetV2 has 53+ layers), un-tuned `SA` shows higher variance (`0.6127 ± 0.2184`) than `Greedy` (`0.9905`), indicating that `SA` benefits from longer cooling schedules or warm-starting from `Greedy`.
