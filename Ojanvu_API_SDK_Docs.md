# Ojanvu Quantum Cloud - API & SDK Documentation

Source: https://cloud.ojanvu.com/#docs

## 2.1 Base URL & Programmatic Overview

All programmatic SDK and REST calls target the production Ojanvu Quantum Cloud API over HTTPS:

**PRODUCTION BASE URL**
```
https://api.ojanvu.com
```

Jobs submitted through the API enter the same priority queue as the Cloud UI and execute on Ojanvu Planck 2 hardware. Solver endpoints accept ?sync=true (default) to wait for completion and return the full result payload, or ?sync=false to return the job_id immediately for asynchronous polling.

## 2.2 Authentication, Keys & Rate Limits

Every protected endpoint requires your provisioned API Key (`oj_live_...`) via either header:

- X-API-Key: <YOUR_API_KEY>
- Authorization: Bearer <YOUR_API_KEY>

| Policy | Limit / Behavior |
| --- | --- |
| Rate Limit | 120 requests / minute per IP on job & solver submission endpoints (429 with Retry-After) |
| Quota Enforcement | Checked before queuing; requests exceeding remaining monthly shots return 403 |
| Key Provisioning | Request or copy your key from the API & SDK tab in https://cloud.ojanvu.com/ |

## 2.3 Python SDK (ojanvu)

**INSTALL PYTHON SDK**
```
pip install ojanvu
```

**PYTHON: OPENQASM CIRCUIT & SOLVERS**
```
import os
from ojanvu import OjanvuClient

client = OjanvuClient(api_key=os.environ["OJANVU_API_KEY"])

# 1. Run an OpenQASM 2.0 Bell State Circuit
bell_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;"""

circuit_res = client.run(bell_qasm, shots=1000, name="Bell-State").result()
print("Counts:", circuit_res.counts)

# 2. Solve a Native Dense QUBO (up to 512 variables, all-to-all)
# Minimizes E(x) = x^T Q x over x_i in {0, 1}
Q = [[-3.0, 2.0, 2.0], [0.0, -3.0, 2.0], [0.0, 0.0, -3.0]]
qubo_res = client.solve_qubo(matrix=Q, shots=1000, name="Native-QUBO-3Var").result()
print("Best bitstring (x_0..x_{n-1}):", qubo_res.best_bitstring)
print("Minimum energy (x^T Q x):", qubo_res.energy)

# 3. Solve a Large-Scale Sparse BQM (513 to 1,000,000 variables)
bqm_job = client.solve_hybrid_qubo(
    n_vars=2000,
    linear=[-3.0] * 2000,
    edges=[[i, (i + 1) % 2000, 2.0] for i in range(2000)],
    block_size=512,
    sweeps=2,
    annealing_steps=60,
    shots_per_block=20,
    name="Sparse-BQM-2000",
)
print("Submitted BQM Job ID:", bqm_job.job_id)
bqm_res = bqm_job.result(timeout_sec=300)
print("Best BQM energy:", bqm_res.energy, "Bitstring len:", len(bqm_res.best_bitstring))
```

## 2.4 Qiskit Provider (qiskit-ojanvu)

Already writing quantum circuits in Qiskit? You do not need to learn a new SDK or rewrite your circuits. qiskit-ojanvu is Ojanvu's official Qiskit SDK v2.0+ (BackendV2) provider. Swap two lines in any existing Qiskit script to run directly on Ojanvu Planck 2 (336-qubit room-temperature optical QPU, all-to-all connectivity) with full support for transpile, batching, BackendSamplerV2, and BackendEstimatorV2.

| Attribute | Details |
| --- | --- |
| PyPI Package | pip install qiskit-ojanvu (pypi.org/project/qiskit-ojanvu) |
| Source & Issues | github.com/ojanvuquantumlabs/qiskit-ojanvu (Apache 2.0) |
| Requirements | Python >= 3.9, Qiskit SDK >= 2.0.0, requests >= 2.28 |
| Qubit Register & Topology | 336 qubits with all-to-all optical connectivity (zero SWAP gate overhead during transpilation) |
| Native Gate Set | 1Q: i, x, y, z, h, s, sdg, t, tdg, sx, sxdg, rx, ry, rz, p, u · 2Q: cx, cz, rzz, cp, crz |
| Bit Ordering | Standard Qiskit MSB-first (c[n-1]...c[0], where c[0] is the rightmost bit) — matches Planck 2 natively |
| Cryptographic Receipts | Every run returns clickable job.verify_urls and result.results[i].header["metadata"] with ojanvu_job_id and execution_mode |

Install the provider from PyPI, then copy your API key from the API & SDK tab on cloud.ojanvu.com and set it as an environment variable (never hardcode keys in Git repositories).

**INSTALL & CONFIGURE API KEY (MACOS / LINUX / WINDOWS)**
```
# 1. Install qiskit-ojanvu (installs Qiskit >= 2.0 automatically if needed)
pip install qiskit-ojanvu

# 2. Set your API key (macOS / Linux)
export OJANVU_API_KEY="oj_live_your_key_here"

# Windows PowerShell:
# $env:OJANVU_API_KEY="oj_live_your_key_here"
```

Replace your existing simulator or provider initialization with OjanvuProvider().get_backend("planck2"). Everything else (QuantumCircuit, transpile, get_counts, V2 Primitives) stays identical:

**BEFORE (QISKIT SIMULATOR / OTHER CLOUD) VS. AFTER (OJANVU PLANCK 2)**
```
# BEFORE (local simulator or another Qiskit provider):
# from qiskit_ibm_runtime import QiskitRuntimeService
# backend = QiskitRuntimeService().backend("ibm_...")

# AFTER (Ojanvu Planck 2 — 2-line swap):
from qiskit_ojanvu import OjanvuProvider
backend = OjanvuProvider().get_backend("planck2")

# Inspect live hardware node details
print("Backend:", backend.name, "| Node ID:", backend.device_id)
print("Qubits:", backend.num_qubits, "| Max batch size:", backend.max_circuits)
```

Always include measurements (qc.measure_all() or explicit qc.measure(q, c)) and run transpile(qc, backend) so any high-level gates (such as ccx Toffoli or swap) are compiled into Planck 2's native gate set.

**PYTHON · FIRST LIVE CIRCUIT (8-QUBIT GHZ STATE)**
```
from qiskit import QuantumCircuit, transpile
from qiskit_ojanvu import OjanvuProvider

provider = OjanvuProvider()  # automatically reads OJANVU_API_KEY
backend = provider.get_backend("planck2")

# Build an 8-qubit GHZ entangled state (scales cleanly up to 336 qubits)
qc = QuantumCircuit(8, name="planck2_ghz_8q")
qc.h(0)
for i in range(7):
    qc.cx(i, i + 1)
qc.measure_all()

# Transpile to Planck 2 native Target and execute live
tqc = transpile(qc, backend)
job = backend.run(tqc, shots=1000)
print("Job ID:", job.cloud_job_ids[0])
print("Status:", job.status())

# Wait for hardware completion (default timeout=300s)
result = job.result(timeout=120)
counts = result.get_counts()
meta = result.results[0].header["metadata"]

print("Counts:", counts)
print("Execution mode:", meta["execution_mode"])
print("Hardware time (s):", meta["execution_time_s"])
print("Public receipt:", job.verify_urls[0])
```

OjanvuBackend works natively with Qiskit's standard V2 Primitives for sampling bitstrings and computing Pauli observable expectation values (<H>):

**QISKIT V2 PRIMITIVES · SAMPLERV2 & ESTIMATORV2**
```
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import BackendSamplerV2, BackendEstimatorV2
from qiskit.quantum_info import SparsePauliOp
from qiskit_ojanvu import OjanvuProvider

backend = OjanvuProvider().get_backend("planck2")

# Prepare a 2-qubit Bell state |Phi+> = (|00> + |11>) / sqrt(2)
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

# 1. BackendSamplerV2 (requires measurements)
qc_meas = qc.copy()
qc_meas.measure_all()
sampler = BackendSamplerV2(backend=backend)
pub_result = sampler.run([transpile(qc_meas, backend)], shots=500).result()[0]
print("SamplerV2 counts:", pub_result.data.meas.get_counts())

# 2. BackendEstimatorV2 (do NOT add measurements; Estimator adds basis rotations)
estimator = BackendEstimatorV2(backend=backend)
observable = SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 1.0)])
est_result = estimator.run([(transpile(qc, backend), observable)]).result()[0]
print("EstimatorV2 <ZZ + XX>:", float(est_result.data.evs))  # Ideal = +2.0
```

Pass a Python list of circuits to backend.run([...]) to dispatch them together via POST /v1/jobs/batch. Lists larger than 20 circuits are chunked automatically.

**BATCH EXECUTION · MULTIPLE CIRCUITS IN ONE CALL**
```
from qiskit import QuantumCircuit, transpile
from qiskit_ojanvu import OjanvuProvider

backend = OjanvuProvider().get_backend("planck2")

circuits = []
for basis in ("Z", "X"):
    qc = QuantumCircuit(2, name=f"bell_{basis}")
    qc.h(0)
    qc.cx(0, 1)
    if basis == "X":
        qc.h([0, 1])
    qc.measure_all()
    circuits.append(transpile(qc, backend))

batch_job = backend.run(circuits, shots=256)
batch_res = batch_job.result()

for i, jid in enumerate(batch_job.cloud_job_ids):
    print(f"Circuit {i} ({jid}):", batch_res.get_counts(i))
```

Ojanvu Planck 2 automatically selects the optimal physical execution path for your Qiskit circuit and reports it transparently in execution_mode:

| Execution Mode | Circuit Class | How It Executes |
| --- | --- | --- |
| NATIVE_OPTICAL_1Q | Single-qubit circuits (1 to 336 qubits) | Direct room-temperature optical execution across all 336 channels. |
| NATIVE_CLIFFORD_MBQC | Multi-qubit Clifford / stabilizer circuits (H, S, Sdg, X, Y, Z, CX, CZ) up to 336Q | Native 336-qubit all-to-all optical MBQC stabilizer execution (Bell, GHZ, 1D/2D Cluster States, QEC, DJ/BV/Hidden Shift). |
| HYBRID_CIRCUIT_CUTTING | Entangled non-Clifford circuits (≤ 5 fused 2Q cuts) | Parallel-packed Mitarai-Fujii optical gate knitting with bit-flip readout twirling. |
| HYBRID_CLIFFORD_T | Deep CX/CZ circuits with non-Clifford 1Q rotations (T, Tdg, RX, RY, RZ) | Howard-Campbell 3-term Clifford+T channel decomposition packed onto Planck 2's native 336Q Clifford engine. |

| Question / Error | Fix |
| --- | --- |
| ValueError: QuantumCircuit has no measurements | Add qc.measure_all() before backend.run(qc) (note: for BackendEstimatorV2, omit measurements because Qiskit adds them). |
| OjanvuAuthError: Missing Ojanvu API key | Run export OJANVU_API_KEY="oj_live_..." or pass OjanvuProvider(api_key="oj_live_...") explicitly. |
| OjanvuTimeoutError on wide 336Q or busy queues | Increase wait timeout: job.result(timeout=300, wait=1.5), or cancel a queued job with job.cancel(). |
| Need 512v Dense QUBO, 1M BQM, Float64 Linear, or VQE? | Use the main Python SDK (pip install ojanvu, Section 2.3 above) which exposes solve_qubo, solve_hybrid_qubo, solve_linear, and solve_hamiltonian. |

## 2.5 REST API Endpoints Reference

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| GET | /v1/health | Public | Service health check |
| GET | /v1/devices | Public | List registered Planck 2 QPUs, status, and max qubits |
| GET | /v1/queue/status | Public | Live queue depths across online devices |
| GET | /v1/auth/me | Required | Verify key/token and fetch user quota & usage stats |
| POST | /v1/jobs | Required | Submit an OpenQASM 2.0 / 3.0 circuit job |
| GET | /v1/jobs | Required | List/search your job history (?limit=&offset=&q=&status=) |
| GET | /v1/jobs/{job_id} | Required | Get detailed job counts, probabilities, telemetry, and result payload |
| GET | /v1/jobs/export | Required | Stream full filtered job history as CSV or JSON (?format=csv\|json) |
| POST | /v1/jobs/{job_id}/cancel | Required | Cancel a queued job or an active BQM job belonging to your account |
| POST | /v1/jobs/{job_id}/retry | Required | Rerun a failed or cancelled job in-place using the same job_id |
| POST | /v1/solve/qubo | Required | Solve a native dense QUBO (up to 512 vars, matrix or sparse linear+edges) |
| POST | /v1/solve/qubo/hybrid | Required | Solve a large-scale sparse BQM (up to 1,000,000 vars) via 512-var native dense optical subproblems |
| GET | /v1/solve/qubo/hybrid/presets | Public | List built-in verifiable BQM benchmark graphs and node limits |
| POST | /v1/solve/ising | Required | Solve an Ising spin model (J, h) on Ojanvu Planck 2 |
| POST | /v1/solve/hamiltonian | Required | Run VQE (ground_state, adapt, vqd, ssvqe) |
| POST | /v1/solve/linear | Required | Solve linear system Ax = b on Ojanvu Planck 2 |

## 2.5 Solvers Request & Response Schemas

| Endpoint | Objective & Sign Convention | Key Output Fields (result) |
| --- | --- | --- |
| /v1/solve/qubo | Minimize E(x) = xᵀ Q x, xᵢ ∈ {0, 1} (up to 512 dense vars; upper-triangular or symmetric matrix, or sparse linear + edges) | best_bitstring (binary list [x₀..xₙ₋₁]), energy / best_energy (lower is better), variables, time_ms |
| /v1/solve/qubo/hybrid | Minimize E(x) = ∑ lᵢ xᵢ + ∑ wᵢⱼ xᵢ xⱼ, xᵢ ∈ {0, 1} (up to 1,000,000 sparse vars) | best_energy, best_bitstring (or best_bitstring_packed_hex when N > 50,000), blocks_completed, total_hw_ms, block_receipts |
| /v1/solve/ising | Minimize physics Ising Hamiltonian H(s) = -sᵀ J s - hᵀ s, sᵢ ∈ {-1, +1} (Jᵢⱼ > 0 ferromagnetic/aligned, Jᵢⱼ < 0 antiferromagnetic/anti-aligned; opposite sign to /v1/solve/qubo's +xᵀ Q x). Pass negated (-J, -h) if your formulation minimizes +sᵀ J s + hᵀ s. | best_bitstring / spins, energy (lower is better), magnetization |
| /v1/solve/hamiltonian | Minimize expectation value ⟨ψ\|H\|ψ⟩ across internal variational iterations (billed shots = sum across all internal iterations) | ground_energy (Ha), trajectory, optimal_params |
| /v1/solve/linear | Solve Ax = b (up to 26 × 26) | x (solution vector), residual_norm (‖Ax - b‖₂) |

**POST /v1/solve/qubo & POST /v1/solve/ising**
```
// POST /v1/solve/qubo?sync=true
{
  "name": "MaxCut-5Node",
  "matrix": [[-3, 2, 2, 0, 2], [0, -3, 2, 2, 0], [0, 0, -4, 2, 2], [0, 0, 0, -3, 2], [0, 0, 0, 0, -3]],
  "shots": 1000,
  "annealing_steps": 30
}

// POST /v1/solve/ising?sync=true
{
  "name": "Ising-Spin-Ring",
  "J": [[0, -1, 0, -1], [-1, 0, -1, 0], [0, -1, 0, -1], [-1, 0, -1, 0]],
  "h": [0.2, -0.1, 0.2, -0.1],
  "shots": 1000,
  "annealing_steps": 30
}
```

**POST /v1/solve/qubo/hybrid (Large-Scale BQM · Up to 1,000,000 Variables)**
```
// POST /v1/solve/qubo/hybrid?sync=false
{
  "name": "Sparse-BQM-5000",
  "n_vars": 5000,
  "linear": [-3.0, -3.0, "..."],
  "edges": [[0, 1, 2.0], [1, 2, 2.0], [0, 2500, 2.0]],
  "block_size": 512,
  "sweeps": 2,
  "max_blocks": 20,
  "annealing_steps": 60,
  "shots_per_block": 20
}
// Poll GET /v1/jobs/{job_id} for live progress, best_energy, best_bitstring (or packed hex for N > 50k), and hardware sub-job IDs.
```

**POST /v1/solve/hamiltonian (VQE) & POST /v1/solve/linear**
```
// POST /v1/solve/hamiltonian?sync=true
{
  "name": "H2-Ground-State",
  "vqe_type": "ground_state",
  "iterations": 15,
  "hamiltonian": [
    {"pauli": "I0 I1", "coeff": -0.8126},
    {"pauli": "Z0", "coeff": 0.1712},
    {"pauli": "Z1", "coeff": 0.1712},
    {"pauli": "Z0 Z1", "coeff": -0.2228},
    {"pauli": "X0 X1", "coeff": 0.0454}
  ]
}

// POST /v1/solve/linear?sync=true
{
  "name": "Covariance-3x3",
  "A": [[4.0, 1.0, -1.0], [1.0, 5.0, 2.0], [-1.0, 2.0, 6.0]],
  "b": [7.0, 14.0, 19.0],
  "iterations": 30
}
```

## 2.6 cURL & Node.js Examples

**cURL: SUBMIT QUBO SOLVE**
```
curl -X POST "https://api.ojanvu.com/v1/solve/qubo?sync=true" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $OJANVU_API_KEY" \
  -d '{"name":"QUBO-Test","matrix":[[-1,2],[2,-1]],"shots":500,"annealing_steps":30}'
```

**cURL: SUBMIT LARGE-SCALE BQM JOB (UP TO 1M VARIABLES)**
```
curl -X POST "https://api.ojanvu.com/v1/solve/qubo/hybrid?sync=false" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $OJANVU_API_KEY" \
  -d '{"name":"BQM-Job","n_vars":1000,"linear":[-3,...],"edges":[[0,1,2.0],[1,2,2.0]],"block_size":512,"sweeps":2}'

# Poll live progress & solution:
curl -H "X-API-Key: $OJANVU_API_KEY" "https://api.ojanvu.com/v1/jobs/<job_id>"
```

**NODE.JS (FETCH): CHECK QUOTA & SUBMIT CIRCUIT**
```
const res = await fetch("https://api.ojanvu.com/v1/jobs", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "X-API-Key": process.env.OJANVU_API_KEY,
  },
  body: JSON.stringify({
    name: "Bell-Node",
    shots: 1000,
    circuit: 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0], q[1];\nmeasure q -> c;',
  }),
});
const job = await res.json();
console.log(job.job_id, job.status);
```

## 2.7 HTTP Status Codes & Troubleshooting

| Status | Meaning | Resolution |
| --- | --- | --- |
| 200 | Success | Request accepted or synchronous job completed |
| 400 | Validation Error | Check matrix dimensions, password length (≥ 8), or field formats |
| 401 | Unauthorized | Provide a valid X-API-Key or sign in again for a fresh session token |
| 403 | Forbidden / Quota | Insufficient role permissions or monthly shot quota exceeded |
| 404 | Not Found | Verify the job_id or device_id |
| 422 | Hardware Telemetry Error | Physical measurement stream mismatch; retry submission |
| 429 | Rate Limit Exceeded | Wait for the seconds indicated in the Retry-After header |
| 500 | Server Error | Retry shortly or contact contact@ojanvu.com |
