# API, CLI & Configuration

This guide documents the **implemented `v0.1.0` Python SDK and CLI** in `quantivex`.

---

## 1. Selecting & Loading a Model

Users can pass either a **local model file path** on their machine or an **in-memory PyTorch `nn.Module`**:

```python
from quantivex import Quantivex

# Option A: Load a saved PyTorch model (.pt / .pth) from disk
qx = Quantivex.from_pretrained("path/to/model.pt")

# Option B: Wrap an in-memory PyTorch nn.Module
qx = Quantivex.from_model(model)
```

---

## 2. Full Python SDK Workflow

```python
import torch
from quantivex import OptimizationConfig, Quantivex

# 1. Load your model
qx = Quantivex.from_pretrained("path/to/model.pt")

# 2. Inspect quantizable layers, parameter counts, and FP32 size
profile = qx.inspect()
print(profile.summary())

# 3. Optimize mixed-precision policy & quantize the model
result = qx.optimize(
    config=OptimizationConfig(
        allowed_precisions=["fp16", "int8", "int4"],
        memory_budget_bytes=profile.total_fp32_bytes // 4,  # e.g., ~75% smaller
        optimizer="simulated_annealing",  # "greedy", "simulated_annealing", "exact", or "planck2"
        seed=42,
    )
)
print(result.summary())

# 4. Run inference with the quantized model
sample_inputs = torch.randn(8, 16)
outputs = result.quantized_model(sample_inputs)

# 5. Evaluate output MSE & latency (median / p95) against the original model
eval_report = result.evaluate(sample_inputs)
print("Output MSE:", eval_report.output_mse)
print("Quantized median latency (ms):", eval_report.quantized_latency_ms_median)

# 6. Export quantized weights, JSON manifests, and HTML report
result.export("quantivex-output/")
```

---

## 3. Using OJANVU Planck 2 (Optional Backend)

When using `optimizer="planck2"`, you can provide your API key in **two ways**:

### Option A: Environment Variable / `.env` (Recommended)
```powershell
# Windows PowerShell
$env:OJANVU_API_KEY = "your-api-key-here"
```
```bash
# Linux / macOS
export OJANVU_API_KEY="your-api-key-here"
```

### Option B: Pass `api_key` Directly in Code
```python
result = qx.optimize(
    config=OptimizationConfig(
        allowed_precisions=["fp16", "int8", "int4"],
        memory_budget_bytes=profile.total_fp32_bytes // 4,
        optimizer="planck2",
        api_key="your-api-key-here",  # hidden from repr/logs
    )
)
```
*Note: `OJANVU_API_KEY` and the official `ojanvu` Python SDK are required for `planck2`. Model weights never leave your machine; only compact QUBO coefficients are sent.*

---

## 4. CLI Usage

Install the package (`pip install -e .`) to register the `quantivex` command:

```bash
# Show version
quantivex --version

# Inspect a saved PyTorch model
quantivex inspect path/to/model.pt

# Optimize, quantize, and export artifacts
quantivex optimize path/to/model.pt \
  --precisions fp16,int8,int4 \
  --memory-budget 1048576 \
  --optimizer simulated_annealing \
  --output quantivex-output
```

---

## 5. Exported Artifacts

Running `result.export("quantivex-output/")` or `quantivex optimize` writes:
- `quantized_model.pt` — Quantized PyTorch `state_dict`.
- `precision-policy.json` — Selected precision, storage bytes, and estimated distortion per layer.
- `metrics.json` — Output MSE and median/p95 latency comparison (when `.evaluate()` was run).
- `run-manifest.json` — UTC timestamp, optimizer, SHA-256 artifact hash, and Python/PyTorch/NumPy versions.
- `report.html` — Human-readable summary report.
