# Experimental Plan & Benchmark Methodology

## 1. Phase-Zero Reproducibility

1. Select a small public model and dataset with permissive licenses.
2. Run `FP32`/`FP16` baseline and a trusted `INT8`/`INT4` quantizer.
3. Collect layer-wise candidate costs and quality metrics.
4. Build a small QUBO and solve it **exhaustively** for ground truth.
5. Run **greedy** and **simulated annealing** on the same QUBO.
6. Submit the same problem to **Planck 2** only after API semantics and account authorization are confirmed.
7. Decode, validate, and apply the best candidate; compare real model quality and runtime.

---

## 2. Initial Benchmark Suite

| Workload | Purpose | Candidate Model |
| --- | --- | --- |
| **Small CNN** | Fast end-to-end test and layer sensitivity | ResNet-18 / MobileNetV2 |
| **Small Transformer** | Attention/MLP mixed precision | DistilBERT or small public transformer |
| **LLM Weight-Only** | Specialized PTQ integration | Small 0.5B–1.5B model (hardware permitting) |
| **SNN Research Workload** | Future extension | Validated SNN benchmark (separate track) |

---

## 3. Required Baselines

Every quantum-assisted experiment must be compared against:
1. Uniform `FP16`, `INT8`, and `INT4` policies (where supported).
2. Greedy sensitivity-per-byte allocation.
3. HAWQ / HAWQ-V2-inspired Pareto allocation (where reproducible).
4. Simulated annealing or a well-defined classical BQM solver.
5. Exact enumeration or MILP/ILP for small instances.

---

## 4. Benchmark Methodology & Reporting Rules

| Metric | Measurement & Reporting Rule |
| --- | --- |
| **Artifact Size** | Exact bytes on disk; distinguish weights-only estimate from full artifact. |
| **Peak RAM / VRAM** | Process peak during load and inference; report hardware and runtime. |
| **Latency** | Warm-up, fixed batch/sequence shapes, repeated trials; report **median** and **p95**. |
| **Throughput** | Tokens/s, samples/s, or inferences/s with batch/context details. |
| **Accuracy / Quality** | Identical held-out dataset and metric for original and quantized models. |
| **Energy** | Only report when measured with a documented power meter or trustworthy hardware counter; otherwise mark unavailable. |
| **Quantum Solve Time** | Separate queue time, preprocessing, remote solve time, polling, and decoding. |
| **End-to-End Time** | Include analysis, solver, quantization, validation, and export. |
