# Quantivex Phase 2 Validation Report

This report documents the Phase 2 experiments saved in `research/phase2/`:
- `research/phase2/phase2_validation.json`
- `research/phase2/comparison_summary.csv`
- `research/phase2/layer_precision_resnet18.csv`

> **Dataset Disclosure:** Labelled Imagenette/ImageNet evaluation is marked **unavailable in the offline sandbox**. Output cosine similarity and prediction agreement below are measured on fixed synthetic inputs relative to the FP32 reference model, and are not labelled classification accuracy.

## 1. Architecture Expansion (EfficientNet-B0 & TinyTransformer)

| Architecture | Configuration | Feasible | Packed Size (MB) | Reduction (%) | Cosine Similarity | Prediction Agreement | Median Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `EfficientNet-B0` | `Uniform FP16` | `True` | `10.466` | `48.84%` | `1.0000` | `1.00` | `82.47` |
| `EfficientNet-B0` | `Uniform INT8` | `True` | `5.472` | `73.25%` | `0.9976` | `0.50` | `133.69` |
| `EfficientNet-B0` | `Uniform INT4` | `True` | `2.974` | `85.46%` | `0.0842` | `0.00` | `136.24` |
| `EfficientNet-B0` | `Mixed Greedy (25%)` | `True` | `5.115` | `75.00%` | `0.8374` | `0.25` | `135.71` |
| `TinyTransformer` | `Uniform FP16` | `True` | `0.253` | `43.58%` | `1.0000` | `1.00` | `1.35` |
| `TinyTransformer` | `Uniform INT8` | `True` | `0.155` | `65.35%` | `1.0000` | `0.96` | `1.29` |
| `TinyTransformer` | `Uniform INT4` | `True` | `0.107` | `76.24%` | `0.9917` | `0.74` | `1.26` |
| `TinyTransformer` | `Mixed Greedy (25%)` | `True` | `0.155` | `65.35%` | `1.0000` | `0.96` | `1.29` |

```mermaid
xychart-beta
    title "Cosine Similarity by Architecture & Configuration"
    x-axis ["EffNet-FP16", "EffNet-INT8", "EffNet-INT4", "EffNet-Mix", "Trans-FP16", "Trans-INT8", "Trans-INT4", "Trans-Mix"]
    y-axis "Cosine Similarity" 0 --> 1.05
    bar [1.0, 0.9976, 0.0842, 0.8374, 1.0, 1.0, 0.9917, 1.0]
```

## 2. Solver Reliability: 10-Seed Simulated Annealing on ResNet-18 (25% Budget)

- **Cosine Similarity:** `mean = 0.9744`, `std = 0.0279`, `min = 0.9076`, `max = 0.9994`
- **Mean Packed Size:** `12.70 MB` (target budget: `11.14 MB`)
- **Strict Budget Feasibility:** `2 / 10` seeds satisfied the strict `11.14 MB` budget.

## 3. Demonstrated Findings vs. Unresolved Limitations

### Demonstrated Findings
- **Real Disk Compression:** `packed_model.pt` consistently achieves `65%`–`75%` disk-size reduction for `INT8` and mixed-precision policies across CNNs and Transformers.
- **Per-Channel INT4 Protection:** `TinyTransformer` retains `CosSim=0.9917` even at `Uniform INT4`, while `Mixed Greedy` on `ResNet-18` achieves `10.94 MB` (`CosSim=0.9978`, `Agree=1.00`).

### Unresolved Limitations & Failed Configurations
- **EfficientNet-B0 Mixed Greedy (`CosSim=0.8374`):** Depthwise-separable convolutions are highly sensitive to `INT4`; `Uniform INT8` (`CosSim=0.9976`) remains superior on `EfficientNet-B0` at `5.47 MB`.
- **SA Budget Feasibility (`2 / 10`):** Soft linear QUBO penalties do not guarantee strict budget compliance; a post-decode repair or slack-variable constraint is needed for `SA`.
- **Labelled Dataset Evaluation:** Requires running outside the offline sandbox with a labelled validation set (e.g., Imagenette).
