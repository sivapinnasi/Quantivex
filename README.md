<div align="center">

# Quantivex

**Precision-Aware Neural Network Optimization**

*Quantivex is a Python SDK for intelligent mixed-precision neural network optimization, combining layer-wise sensitivity analysis, quality-constrained bit allocation, and classical or quantum-assisted optimization.*

[Installation](#installation) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [API Guide](#api-guide) · [Docs](docs/index.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://img.shields.io/badge/CI-11%20tests%20passing-brightgreen.svg)](.github/workflows/ci.yml)

</div>

---

## Overview

| Capability | Details |
| --- | --- |
| **Model Inspection** | PyTorch (`.pt`, `.pth`, `nn.Module`), GGUF (`.gguf`), and ONNX (`.onnx`) |
| **Sensitivity Analysis** | Activation-aware layer-output reconstruction error (with weight L2 fallback) |
| **Precision & Packing** | `FP16`, `INT8`, and per-output-channel `INT4` with compact `packed_model.pt` export |
| **Classical Solvers** | `greedy`, `simulated_annealing`, and `exact` enumeration (local CPU) |
| **Optional Quantum Backend** | Ojanvu Planck 2 QUBO solver via `OjanvuClient.solve_qubo(...)` |

---

## Installation

```bash
pip install quantivex
```

For local development from source:

```bash
git clone https://github.com/sivapinnasi/Quantivex.git
cd Quantivex
pip install -e ".[dev]"
```

---

## Authentication (Optional Planck 2 Backend)

Obtain an API key from [cloud.ojanvu.com](https://cloud.ojanvu.com/) and set it in your environment:

```bash
# Linux / macOS
export OJANVU_API_KEY="oj_live_your_key_here"
```

```powershell
# Windows (PowerShell)
$env:OJANVU_API_KEY="oj_live_your_key_here"
```

Or pass it directly in Python via `OptimizationConfig(optimizer="planck2", api_key="oj_live_your_key_here")`.

---

## Quickstart

```python
import torch
from quantivex import OptimizationConfig, Quantivex

qx = Quantivex.from_pretrained("path/to/model.pt")
profile = qx.inspect()

result = qx.optimize(
    config=OptimizationConfig(
        allowed_precisions=["fp16", "int8", "int4"],
        memory_budget_bytes=profile.total_fp32_bytes // 4,
        optimizer="simulated_annealing",
        seed=42,
    ),
    calibration_data=torch.randn(8, 3, 224, 224),
)

ev = result.evaluate(torch.randn(8, 3, 224, 224))
print(f"Cosine Similarity: {ev.cosine_similarity:.4f}")
result.export("quantivex-output")
```

---

## Benchmarks

### 1. Quantivex vs. PyTorch &amp; ONNX Runtime (`benchmarks/compare_with_pytorch.py`, `benchmarks/compare_with_onnxruntime.py`)

| Method | Disk Size | Reduction vs. FP32 | Cosine Similarity |
| --- | --- | --- | --- |
| `FP32 Baseline` | `1039.6 KB` | `0.0%` | `1.0000` |
| `PyTorch Dynamic INT8` | `266.5 KB` | `74.4%` | `0.9996` |
| `ONNX Runtime Dynamic INT8` | `264.7 KB` | `74.5%` | `0.9999` |
| **`Quantivex Mixed (25% budget)`** | **`203.1 KB`** | **`80.5%`** | **`0.9956`** |

```mermaid
xychart-beta
    title "Disk Size Comparison (KB) - Lower is Better"
    x-axis ["FP32 Baseline", "PyTorch INT8", "ONNX Runtime INT8", "Quantivex Mixed"]
    y-axis "Size (KB)" 0 --> 1100
    bar [1039.6, 266.5, 264.7, 203.1]
```

### 2. Multi-Architecture Validation (ResNet-18 & MobileNetV2)

| Architecture | Configuration | Packed Size | Reduction | Cosine Similarity | Top-1 Agreement |
| --- | --- | --- | --- | --- | --- |
| **ResNet-18** *(44.67 MB)* | `Uniform INT8` | `11.25 MB` | `74.80%` | `0.9989` | `1.00` |
| **ResNet-18** *(44.67 MB)* | `Uniform INT4` | `5.69 MB` | `87.27%` | `0.3876` | `0.00` |
| **ResNet-18** *(44.67 MB)* | **`Mixed Greedy (25%)`** | **`10.94 MB`** | **`75.52%`** | **`0.9978`** | **`1.00`** |
| **MobileNetV2** *(13.60 MB)* | `Uniform INT8` | `3.68 MB` | `72.98%` | `0.9965` | `1.00` |
| **MobileNetV2** *(13.60 MB)* | `Uniform INT4` | `2.02 MB` | `85.15%` | `0.0336` | `0.00` |
| **MobileNetV2** *(13.60 MB)* | **`Mixed Greedy (25%)`** | **`3.38 MB`** | **`75.14%`** | **`0.9905`** | **`1.00`** |

---

## API Guide

- **Complete User Guide:** [docs/user-guide.md](docs/user-guide.md)
- **How-To Python Examples:** [how to use/](how%20to%20use/01_basic_inspect_and_quantize.py)
- **Generalization & Pareto Report:** [research/GENERALIZATION_REPORT.md](research/GENERALIZATION_REPORT.md)
- **Phase 2 Validation Report:** [research/PHASE2_VALIDATION_REPORT.md](research/PHASE2_VALIDATION_REPORT.md)
- **Full Literature Review:** [docs/literature-review.md](docs/literature-review.md)

### Optional Ecosystem Adapters
Quantivex provides built-in adapter hooks in `quantivex.quantization.adapters` for optional third-party backends (`torchao`, `bitsandbytes`, `autogptq`, `autoawq`, `onnxruntime`). These can be paired with either classical solvers or **Ojanvu Planck 2** (`optimizer="planck2"`).

### Research Foundations
- **Jacob et al. (2018):** *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (CVPR)
- **Dong et al. (2019, 2020):** *HAWQ* & *HAWQ-V2: Hessian Aware trace-Weighted Quantization* (NeurIPS)
- **Frantar et al. (2022):** *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*
- **Xiao et al. (2023):** *SmoothQuant* & **Lin et al. (2023):** *AWQ: Activation-aware Weight Quantization*
- **Lai et al. (2025):** *Mixed-Precision Neural Network Quantization with Quantum-Inspired Annealers* (ISOCC)

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Credits

**Quantivex** is developed independently by **Pinnasi Siva Kumar** with the support of **Ojanvu Quantum Labs** ([ojanvu.com](https://ojanvu.com/) · [cloud.ojanvu.com](https://cloud.ojanvu.com/)), creators of the Planck 2 336-qubit room-temperature optical quantum computer with all-to-all connectivity.

## License

Apache-2.0 — see [LICENSE](LICENSE).
