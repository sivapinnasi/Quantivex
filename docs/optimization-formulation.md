# Optimization Formulation

## 1. Mixed-Precision QUBO / BQM Formulation

For each quantizable module $i$ and precision option $p \in P_i$, define a binary decision variable:

$$x_{i,p} \in \{0, 1\}$$

where $x_{i,p} = 1$ indicates that module $i$ is assigned precision $p$.

### Hard Constraints
1. **One-hot precision selection:** Every module must be assigned exactly one precision:

$$\sum_{p \in P_i} x_{i,p} = 1 \quad \forall i$$

2. **Memory / Storage budget:** Total estimated memory must not exceed budget $B$:

$$\sum_{i, p} M_{i,p} x_{i,p} \le B$$

### Objective Function
A first-order additive objective minimizes total estimated distortion $D_{i,p}$:

$$\min \sum_{i, p} D_{i,p} x_{i,p}$$

*(Optional latency or energy proxy terms $C_{i,p}$ can be included in the linear objective when measured.)*

### QUBO Penalty Encoding
To convert into an unconstrained QUBO:
- **One-hot penalty:** $\lambda_1 \sum_i \left(\sum_{p \in P_i} x_{i,p} - 1\right)^2$
- **Memory budget penalty:** Encoded using a justified slack-variable or scaled penalty construction.

> **Engineering Note on Scaling:** Avoid blindly squaring a large memory residual without scaling analysis; large coefficient magnitudes can make the QUBO ill-conditioned. Normalize coefficients, document penalty selection, and always run local feasibility checks after decoding.

### Optional Pairwise Interaction Terms
When supported by empirical evidence, pairwise layer-interaction terms may be added:

$$\sum_{i < j, p, q} J_{i,p,j,q} x_{i,p} x_{i,q}$$

Begin with additive costs and quantify the gap between the surrogate score and true held-out task metric before introducing denser quadratic terms.

---

## 2. Sensitivity & Distortion Estimation

1. **Calibration-Based Reconstruction Error:** Compare full-precision layer outputs against candidate quantized outputs on representative local calibration samples.
2. **Hessian / Trace-Based Sensitivity (Advanced):** Estimate Hessian traces using stochastic methods rather than materializing full Hessians for large models.
3. **LLM-Specific Adapters:** Integrate mature `GPTQ`, `AWQ`, and `SmoothQuant` implementations for transformer/LLM workloads rather than relying on a single generic quantizer.
4. **End-to-End Validation:** Recompute the actual model-level metric on a held-out validation set after quantization; reject candidates that violate `max_quality_drop`.

---

## 3. Solver Backends

### Classical Baselines (Always Available)
- **Greedy:** Sensitivity-per-byte heuristic allocation.
- **Simulated Annealing:** Classical BQM/QUBO metaheuristic baseline.
- **Exact Enumeration / MILP:** Ground-truth solver for small problem instances.

### Optional Quantum / Hybrid Backend (OJANVU Planck 2)
Integration with OJANVU Planck 2 is strictly modular behind the `backends/planck2.py` adapter using the official `ojanvu` Python SDK:
- Performs capability handshake (solver modes, variable limits, coefficient bounds, quotas).
- Submits only the compact QUBO/BQM problem and experiment ID.
- Re-evaluates energy and every hard constraint locally—never trusts a remote sample without validation.
- Records exact provider execution mode (native quantum hardware, hybrid solver, or classical preprocessing) from provider metadata.
