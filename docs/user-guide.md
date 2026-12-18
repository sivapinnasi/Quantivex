# Quantivex Complete User Guide

This guide walks through every step of installing, configuring, and running Quantivex in Python and from the command line.

## 1. Installation

Quantivex requires Python 3.10 or newer, PyTorch, and NumPy.

```bash
# Clone or navigate to the repository
cd Quantivex

# Install in editable mode
pip install -e .
```

Optional packages:
- `pip install ojanvu` if you want to run optimization jobs on OJANVU Planck 2.
- `pip install onnx` if you want to inspect `.onnx` model files.
- `pip install torchvision` if you want to run the ResNet-18 example.

Verify the installation:

```bash
python -m quantivex.cli --version
```

## 2. Loading a Model

Quantivex supports three ways to load a model:

### From an in-memory PyTorch model

```python
from quantivex import Quantivex

qx = Quantivex.from_model(model)
```

### From a saved PyTorch file on disk

```python
qx = Quantivex.from_pretrained("path/to/model.pt")
```

### From a GGUF or ONNX file on disk

Quantivex detects `.gguf` and `.onnx` files automatically from the file extension:

```python
qx_gguf = Quantivex.from_pretrained("path/to/model.gguf")
qx_onnx = Quantivex.from_pretrained("path/to/model.onnx")
```

## 3. Inspecting Layers and Memory Footprint

Call `inspect()` to list all quantizable layers (`Linear`, `Conv2d`, `Embedding`, or GGUF/ONNX tensors), their shapes, parameter counts, and `FP32` sizes:

```python
profile = qx.inspect()
print(profile.summary())
print("Total FP32 bytes:", profile.total_fp32_bytes)
```

## 4. Configuring Optimization

Use `OptimizationConfig` to set your target precisions, memory budget, and solver:

```python
from quantivex import OptimizationConfig

config = OptimizationConfig(
    allowed_precisions=["fp16", "int8", "int4"],
    memory_budget_bytes=profile.total_fp32_bytes // 4,
    optimizer="simulated_annealing",
    seed=42,
)
```

### Available Solvers

| Solver | Description | Requirements |
| --- | --- | --- |
| `greedy` | Fast sensitivity-per-byte heuristic | Local CPU only |
| `simulated_annealing` | NumPy QUBO annealer | Local CPU only |
| `exact` | Exhaustive search (up to 20 variables) | Local CPU only |
| `planck2` | OJANVU Planck 2 QUBO solver | `ojanvu` package and API key |

### Passing the OJANVU API Key

You can set the `OJANVU_API_KEY` environment variable:

```powershell
$env:OJANVU_API_KEY = "your-api-key"
```

Or pass `api_key` directly in `OptimizationConfig` (it is hidden from `repr` and logs):

```python
config = OptimizationConfig(
    allowed_precisions=["fp16", "int8", "int4"],
    memory_budget_bytes=profile.total_fp32_bytes // 4,
    optimizer="planck2",
    api_key="your-api-key",
)
```

## 5. Running Optimization and Evaluation

Run `optimize()` to compute the precision policy and quantize the model, then call `evaluate()` with representative input tensors to measure output MSE and latency:

```python
import torch

result = qx.optimize(config=config)
print(result.summary())

sample_inputs = torch.randn(8, 64)
eval_report = result.evaluate(sample_inputs)
print("Output MSE:", eval_report.output_mse)
print("Median latency (ms):", eval_report.quantized_latency_ms_median)
print("p95 latency (ms):", eval_report.quantized_latency_ms_p95)
```

## 6. Exporting Artifacts

Call `export()` to save all outputs to a directory:

```python
out_dir = result.export("quantivex-output")
```

For PyTorch models, this writes:
- `quantized_model.pt`: Reloadable quantized `state_dict`.
- `packed_model.pt`: Compact `INT8` and `INT4` packed weights.
- `precision-policy.json`: Selected precision and estimated distortion per layer.
- `metrics.json`: Output MSE and latency measurements.
- `run-manifest.json`: Timestamp, solver name, artifact hash, and environment versions.
- `report.html`: Summary table viewable in any browser.

For GGUF models, `export()` writes `precision-policy.json`, `metrics.json`, `run-manifest.json`, and `report.html`.

## 7. Reloading a Quantized PyTorch Model

```python
import torch

loaded_model = build_your_model()
loaded_model.load_state_dict(
    torch.load("quantivex-output/quantized_model.pt", weights_only=True)
)
loaded_model.eval()
```

## 8. Command-Line Interface

```bash
# Inspect a PyTorch or GGUF model
python -m quantivex.cli inspect path/to/model.pt

# Optimize and export artifacts
python -m quantivex.cli optimize path/to/model.pt --precisions fp16,int8,int4 --optimizer simulated_annealing --output quantivex-output
```

## 9. Extending with Custom Adapters

Register custom quantization functions in `quantivex.quantization.adapters`:

```python
from quantivex.quantization.adapters import get_adapter, list_adapters, register_adapter

register_adapter("my_quantizer", my_fn)
print(list_adapters())
fn = get_adapter("my_quantizer")
```
