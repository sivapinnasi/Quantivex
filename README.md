<div align="center">

# Quantivex

**Precision-Aware Neural Network Optimization**

*Intelligent mixed-precision neural network optimization combining layer-wise sensitivity analysis, quality-constrained bit allocation, and classical or quantum-assisted optimization.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://img.shields.io/badge/CI-11%20tests%20passing-brightgreen.svg)](.github/workflows/ci.yml)

**Independent Research Project** · Researcher: **Pinnasi Siva Kumar**

</div>

---

## What Quantivex Does

<table>
  <thead>
    <tr>
      <th>Stage</th>
      <th>What Happens</th>
      <th>Supported Formats / Solvers</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. Inspect</strong></td>
      <td>Profiles layers, shapes, parameter counts, and FP32 memory footprint.</td>
      <td>PyTorch (<code>.pt</code>, <code>.pth</code>, <code>nn.Module</code>), GGUF (<code>.gguf</code>), ONNX (<code>.onnx</code>)</td>
    </tr>
    <tr>
      <td><strong>2. Sensitivity</strong></td>
      <td>Measures activation-aware layer-output reconstruction error (or weight L2 fallback).</td>
      <td><code>fp16</code>, <code>int8</code>, <code>int4</code> (per-output-channel)</td>
    </tr>
    <tr>
      <td><strong>3. Optimize</strong></td>
      <td>Solves constrained bit allocation under your memory budget.</td>
      <td><code>greedy</code>, <code>simulated_annealing</code>, <code>exact</code>, <code>planck2</code> (optional)</td>
    </tr>
    <tr>
      <td><strong>4. Evaluate &amp; Export</strong></td>
      <td>Measures MSE, MAE, cosine similarity, agreement, latency, and packs weights.</td>
      <td><code>quantized_model.pt</code>, <code>packed_model.pt</code>, JSON, <code>report.html</code></td>
    </tr>
  </tbody>
</table>

---

## Quickstart

```python
import torch
from quantivex import OptimizationConfig, Quantivex

# 1. Load a PyTorch model from disk (or pass an nn.Module via Quantivex.from_model)
qx = Quantivex.from_pretrained("path/to/model.pt")
profile = qx.inspect()

# 2. Optimize mixed-precision policy & quantize (25% of FP32 size)
result = qx.optimize(
    config=OptimizationConfig(
        allowed_precisions=["fp16", "int8", "int4"],
        memory_budget_bytes=profile.total_fp32_bytes // 4,
        optimizer="simulated_annealing",
        seed=42,
    ),
    calibration_data=torch.randn(8, 3, 224, 224),
)

# 3. Evaluate & export artifacts
result.evaluate(torch.randn(8, 3, 224, 224))
result.export("quantivex-output")
```

<details>
<summary><strong>Click to expand: CLI &amp; Optional OJANVU Planck 2 Usage</strong></summary>

```bash
# Inspect a PyTorch or GGUF model
python -m quantivex.cli inspect path/to/model.pt

# Optimize and export
python -m quantivex.cli optimize path/to/model.pt --precisions fp16,int8,int4 --optimizer simulated_annealing --output quantivex-output
```

To use the optional **OJANVU Planck 2** backend, set `OJANVU_API_KEY` in your environment or pass `api_key="..."` in `OptimizationConfig(optimizer="planck2", api_key="...")`.

</details>

---

## Measured Validation Results (ResNet-18 &amp; MobileNetV2)

<table>
  <thead>
    <tr>
      <th>Architecture</th>
      <th>Configuration</th>
      <th>Packed Size (MB)</th>
      <th>Reduction</th>
      <th>Cosine Similarity</th>
      <th>Top-1 Agreement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4"><strong>ResNet-18</strong><br><em>(44.67 MB FP32)</em></td>
      <td>Uniform FP16</td>
      <td>22.39 MB</td>
      <td>49.87%</td>
      <td>1.0000</td>
      <td>1.00</td>
    </tr>
    <tr>
      <td>Uniform INT8</td>
      <td>11.25 MB</td>
      <td>74.80%</td>
      <td>0.9989</td>
      <td>1.00</td>
    </tr>
    <tr>
      <td>Uniform INT4</td>
      <td>5.69 MB</td>
      <td>87.27%</td>
      <td>0.3876</td>
      <td>0.00</td>
    </tr>
    <tr>
      <td><strong>Mixed Greedy (25% budget)</strong></td>
      <td><strong>10.94 MB</strong></td>
      <td><strong>75.52%</strong></td>
      <td><strong>0.9978</strong></td>
      <td><strong>1.00</strong></td>
    </tr>
    <tr>
      <td rowspan="4"><strong>MobileNetV2</strong><br><em>(13.60 MB FP32)</em></td>
      <td>Uniform FP16</td>
      <td>6.98 MB</td>
      <td>48.65%</td>
      <td>1.0000</td>
      <td>1.00</td>
    </tr>
    <tr>
      <td>Uniform INT8</td>
      <td>3.68 MB</td>
      <td>72.98%</td>
      <td>0.9965</td>
      <td>1.00</td>
    </tr>
    <tr>
      <td>Uniform INT4</td>
      <td>2.02 MB</td>
      <td>85.15%</td>
      <td>0.0336</td>
      <td>0.00</td>
    </tr>
    <tr>
      <td><strong>Mixed Greedy (25% budget)</strong></td>
      <td><strong>3.38 MB</strong></td>
      <td><strong>75.14%</strong></td>
      <td><strong>0.9905</strong></td>
      <td><strong>1.00</strong></td>
    </tr>
  </tbody>
</table>

```mermaid
xychart-beta
    title "ResNet-18 Pareto Frontier: Cosine Similarity vs. Budget (%)"
    x-axis ["20%", "25%", "30%", "40%", "50%"]
    y-axis "Cosine Similarity" 0.98 --> 1.005
    line [0.9913, 0.9978, 0.9999, 1.0000, 1.0000]
```

---

## Documentation &amp; Guides

- [Complete User Guide](docs/user-guide.md)
- [How-To Python Examples](how%20to%20use/01_basic_inspect_and_quantize.py)
- [System Architecture](docs/architecture.md)
- [Optimization Formulation](docs/optimization-formulation.md)
- [Generalization &amp; Pareto Report](research/GENERALIZATION_REPORT.md)
- [Phase 2 Validation Report](research/PHASE2_VALIDATION_REPORT.md)

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
