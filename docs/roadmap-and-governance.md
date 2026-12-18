# Roadmap, Governance & Claim Guardrails

## 1. Release Plan

| Release | Scope | Exit Criteria |
| --- | --- | --- |
| **0.1.0** *(Research Preview)* | PyTorch inspect, INT8 baseline, mixed-precision policy, QUBO builder, greedy + simulated annealing, report | End-to-end tests pass on reference models; reproducible run manifest; no mandatory cloud dependency. |
| **0.2.0** *(Planck Integration Preview)* | Official OJANVU SDK adapter, capability check, native QUBO/BQM jobs | Verified account access; schema and limits tested; remote results validated locally; no silent fallback. |
| **0.3.0** *(Model Coverage)* | ONNX and selected LLM quantizer adapters (`GPTQ`, `AWQ`) | Compatibility matrix and regression tests published. |
| **0.5.0** *(Research Release)* | Benchmark suite, paper reproduction, SNN experiment plugin | Reproducible comparisons and documented limitations. |
| **1.0.0** *(Stable)* | Stable API, security review, docs, packaging, and support policy | Backward compatibility, license review, CI matrix, signed release, complete documentation. |

---

## 2. `v0.1.0` Definition of Done

- Installable from a clean Python 3.10+ environment.
- CLI and Python API operate in classical-only mode.
- Model inspection produces stable structured output.
- One reference PTQ method works end-to-end.
- QUBO construction is unit-tested against hand-calculated small instances.
- Solver outputs are checked for one-hot and budget feasibility.
- Quantized model reloads and runs in the declared target runtime.
- Original and quantized models are evaluated on identical held-out inputs.
- HTML/JSON report contains model hash, config, metrics, and limitations.
- Documentation states supported models, operators, formats, and hardware.

---

## 3. Key Risks & Mitigations

| Risk | Mitigation |
| --- | --- |
| **Quantum solver does not outperform classical** | Keep classical product valuable; publish neutral comparisons; optimize for workflow and auditability. |
| **QUBO surrogate poorly predicts accuracy** | Use held-out evaluation, calibration, sensitivity estimates, and iterative candidate refinement. |
| **QUBO coefficient scaling is unstable** | Normalize terms, test penalty bounds, exact-solve small cases, validate every sample. |
| **Quantizer/kernel unsupported for target device** | Separate storage compression from execution acceleration; publish runtime compatibility. |
| **Model/data privacy concerns** | Local-first processing, payload preview, explicit consent, no default model uploads. |

---

## 4. Public Claim Guardrails

1. Say **"quantum-assisted candidate search"** when Planck 2 is used to generate or rank optimization candidates.
2. Say **"hybrid solver"** only when the provider's actual execution mode is hybrid.
3. Do **not** say **"quantum-accelerated quantization"** unless end-to-end speedup has been measured against strong baselines.
4. Do **not** claim quantum advantage from a single successful hardware run.
5. Report classical preprocessing, decomposition, solver time, queue time, and end-to-end runtime separately.
6. Report model quality using the named dataset, metric, baseline, hardware, and statistical methodology.
