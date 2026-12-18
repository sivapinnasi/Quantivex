# System Architecture

## 1. High-Level Architecture

Quantivex is designed as a **local-first orchestration pipeline with an optional remote optimization adapter**. Model weights, prompts, and calibration samples remain on the user's machine by default.

```
[Local Model + Calibration Data]
        │
        ▼
[Model Adapter & Inspector] ──► Layer metadata, shapes, baseline size
        │
        ▼
[Sensitivity & Cost Estimator] ──► Per-layer distortion D(i,p) & memory M(i,p)
        │
        ▼
[QUBO / BQM Problem Builder] ──► Compact optimization payload
        │
        ├──► [Classical Solvers] (Greedy, Simulated Annealing, Exact)
        │
        └──► [Optional Quantum Adapter] (e.g., Planck 2 via official SDK)
                │
                ▼
[Local Feasibility & Quality Validator] ──► Held-out evaluation
                │
                ▼
[Quantization & Export] ──► Model artifact + JSON/HTML reports + RunManifest
```

### Architectural Layers

| Layer | Responsibilities | Suggested Implementation |
| --- | --- | --- |
| **Public API / CLI** | Stable user entry points and configuration | Python package, Typer CLI, Pydantic config |
| **Model Adapters** | Load and inspect supported formats | PyTorch, ONNX Runtime |
| **Analysis** | Layer metadata, sensitivity, memory estimates | PyTorch hooks, FX where feasible, NumPy |
| **Quantization** | Apply chosen numerical formats | PyTorch AO / ONNX Runtime / external adapters |
| **Optimization Formulation** | Variables, costs, constraints, QUBO/BQM | Internal canonical model; optional `dimod` adapter |
| **Solver Backends** | Greedy, simulated annealing, Planck 2 | Backend interface; official `ojanvu` SDK |
| **Validation** | Task quality and output comparison | User metrics, KL divergence where appropriate |
| **Benchmarking** | Latency, throughput, memory, and energy | `time.perf_counter`, `psutil`, platform profilers |
| **Artifacts** | Model, policy, report, run manifest | JSON, HTML, model-specific export |

---

## 2. Proposed Repository Layout

```text
quantivex/
  __init__.py
  api.py
  config.py
  exceptions.py
  logging.py
  models/
    base.py
    pytorch_adapter.py
    onnx_adapter.py
    registry.py
  analysis/
    inspector.py
    sensitivity.py
    hessian.py
    activation_stats.py
    memory_estimator.py
  calibration/
    dataset.py
    collectors.py
  quantization/
    base.py
    int8_ptq.py
    int4_weight_only.py
    mixed_precision.py
    adapters/
      pytorch_ao.py
      gptq.py
      awq.py
      onnxruntime.py
  optimization/
    problem.py
    variables.py
    objectives.py
    constraints.py
    qubo.py
    bqm.py
    decoding.py
  backends/
    base.py
    greedy.py
    simulated_annealing.py
    planck2.py
  evaluation/
    quality.py
    latency.py
    memory.py
    throughput.py
    energy.py
  export/
    exporter.py
    manifest.py
    report.py
  cli/
    main.py
tests/
  unit/
  integration/
  hardware/
examples/
benchmarks/
docs/
pyproject.toml
README.md
LICENSE
```

---

## 3. Canonical Optimization Data Model

| Object | Required Fields |
| --- | --- |
| `OptimizationProblem` | `problem_id`, `variable_names`, `linear_terms`, `quadratic_terms`, `constraints`, `objective_units`, `normalization`, `source_model_hash` |
| `PrecisionOption` | `name`, `weight_bits`, `activation_bits`, `storage_bytes`, `estimated_distortion`, `runtime_support` |
| `SolverRequest` | `backend`, `problem_hash`, `timeout`, `sample_count`, `seed` (if supported), `metadata` |
| `SolverResult` | `backend`, `job_id`, `samples`, `energies`, `best_sample`, `provider_metadata`, `receipt`, `timestamps` |
| `PrecisionPolicy` | `module_name`, `selected_precision`, `estimated_cost`, `measured_cost`, `rationale` |
| `RunManifest` | `model_hash`, `config`, `package_versions`, `calibration_fingerprint`, `solver_metadata`, `metrics`, `artifact_hashes` |

---

## 4. Security, Privacy & Error Handling

### Security & Privacy Rules
- **Local-First:** No model weights, prompts, calibration records, or validation samples leave the local machine by default.
- **Minimal Payload:** Remote optimization payloads contain only QUBO/BQM coefficients and variable labels (with optional hashing/pseudonymization).
- **Dry-Run Inspection:** Users can inspect the exact remote payload before submission.
- **Credential Hygiene:** API keys are read only from environment variables (e.g., `OJANVU_API_KEY`) or OS credential stores, and are redacted from logs and exceptions.
- **Safe Deserialization:** Avoid untrusted pickle-based model files without explicit user awareness; prefer safer formats where possible.

### Error Handling Categories
- **Unsupported model/operator:** Fail with precise module/operator name and supported alternatives.
- **Infeasible constraints:** Return an infeasibility report; never silently relax user constraints.
- **Quantum quota/authentication:** Return actionable provider error; allow classical fallback only if explicitly enabled by the user.
- **Invalid solver sample:** Reject or repair only under an explicit documented repair policy; record the original sample.
- **Quality threshold failure:** Mark candidate rejected, preserve metrics, and offer the next candidate if available.
