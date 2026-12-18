# Literature Review & Research Gaps

## 1. Core Quantization Papers

| Paper | Relevance to Quantivex | Access |
| --- | --- | --- |
| **Jacob et al. (2018)**, *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR | Foundational integer-only inference and QAT reference; establishes practical weight/activation quantization. | [CVPR 2018](https://mlanthology.org/cvpr/2018/jacob2018cvpr-quantization/) |
| **Dong et al. (2019)**, *HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision* | Second-order sensitivity for mixed-precision selection; informs layer sensitivity module. | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) |
| **Dong et al. (2020)**, *HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks*, NeurIPS | Hessian trace sensitivity and Pareto-frontier bit allocation; key baseline. | [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html) |
| **Frantar et al. (2022)**, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | Second-order, one-shot weight quantization for transformers/LLMs; integrate as adapter. | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) |
| **Xiao et al. (2023)**, *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* | Activation outlier smoothing and W8A8 PTQ for LLMs. | [MIT Han Lab](https://hanlab.mit.edu/projects/smoothquant) |
| **Lin et al. (2023)**, *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* | Activation-aware protection of salient weights; important INT4 LLM baseline. | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) |

---

## 2. Quantum Optimization & QUBO Papers

| Paper | Relevance to Quantivex | Access |
| --- | --- | --- |
| **Farhi, Goldstone & Gutmann (2014)**, *A Quantum Approximate Optimization Algorithm* | Foundational QAOA; relevant only to a future circuit-based backend, not native QUBO solver calls. | [arXiv:1411.4028](https://arxiv.org/abs/1411.4028) |
| **Enomoto et al. (2023)**, *Continuous-variable quantum approximate optimization on a programmable photonic quantum processor*, Phys. Rev. Research 5, 043005 | Relevant photonic/CV hybrid optimization precedent; study exact scale before extrapolating. | [PRR 2023](https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.5.043005) |
| **Lai et al. (2025)**, *Mixed-Precision Neural Network Quantization with Quantum-Inspired Annealers*, ISOCC 2025 | **Highest-priority adjacent work:** mixed-precision quantization formulated as QUBO. Essential differentiation checkpoint. | [DOI: 10.1109/ISOCC66390.2025.11329857](https://doi.org/10.1109/ISOCC66390.2025.11329857) |
| **Lai et al. (2025)**, *Towards arbitrary QUBO optimization: analysis of classical and quantum-activated feedforward neural networks*, MLST 6, 025049 | Broader QUBO solver and quantum-activated NN context; not a quantization method. | [IOPscience](https://iopscience.iop.org/article/10.1088/2632-2153/addb97) |

---

## 3. Research Priority & Gap Analysis

| Priority | Research Question | Planned Work |
| --- | --- | --- |
| **P0** | Can layer-wise mixed precision be formulated as a valid, useful QUBO/BQM? | Reproduce small QUBO allocation; compare with exhaustive search and ILP/MILP. |
| **P0** | Does quantum-assisted optimization find feasible policies competitive with classical baselines? | Same instances, same objective, multiple seeds, statistical reporting. |
| **P1** | How well do surrogate layer errors predict end-to-end task quality? | Measure correlation between estimated cost and validation degradation. |
| **P1** | Can interaction terms improve policy quality enough to justify denser QUBO? | Compare additive vs. pairwise interaction models at increasing sizes. |
| **P1** | Does solver selection remain useful under realistic hardware constraints? | Include kernel support, memory bandwidth, and latency estimates. |
| **P2** | Can the approach transfer to SNN precision allocation? | Add spike timing, firing-rate, and membrane-potential constraints. |
