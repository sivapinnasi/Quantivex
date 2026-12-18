"""Optional OJANVU Planck 2 quantum/hybrid solver backend."""

import os
from typing import Optional, Tuple
import numpy as np

from quantivex.exceptions import QuantivexError
from quantivex.optimization.qubo import QUBOProblem


def solve_planck2(
    problem: QUBOProblem,
    num_reads: int = 1000,
    api_key: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Submit a QUBOProblem to OJANVU Planck 2 via `OjanvuClient.solve_qubo`.

    Reads `api_key` if passed directly, otherwise falls back to `OJANVU_API_KEY`.
    """
    resolved_key = api_key or os.environ.get("OJANVU_API_KEY")
    if not resolved_key:
        raise QuantivexError(
            "OJANVU_API_KEY is not set and no api_key was provided. "
            "Pass api_key in OptimizationConfig, set OJANVU_API_KEY, "
            "or use a classical optimizer ('greedy', 'simulated_annealing', 'exact')."
        )

    try:
        import ojanvu  # type: ignore
    except ImportError as exc:
        raise QuantivexError(
            "The official 'ojanvu' Python SDK is not installed. "
            "Install it with `pip install ojanvu` or use a classical optimizer."
        ) from exc

    client = ojanvu.OjanvuClient(api_key=resolved_key)
    job = client.solve_qubo(
        matrix=problem.Q.tolist(),
        shots=num_reads,
        name="quantivex-mixed-precision",
    )
    res = job.wait() if hasattr(job, "wait") else job.result()

    n = len(problem.variable_names)

    # Extract bitstring from QuantumJobResult / QuboResult / dict
    if hasattr(res, "get_counts"):
        counts = res.get_counts()
        if not counts:
            raise QuantivexError("Planck 2 returned empty counts.")
        best_x = None
        best_energy = float("inf")
        for bstr in counts:
            clean = str(bstr).strip().replace(" ", "")
            if len(clean) >= n:
                cand = np.array([int(ch) for ch in clean[:n]], dtype=np.int8)
                e = problem.evaluate_energy(cand)
                if e < best_energy:
                    best_energy = e
                    best_x = cand
        if best_x is None:
            raise QuantivexError(f"Planck 2 returned no bitstrings of length >= {n}.")
        return best_x, best_energy

    if hasattr(res, "bitstring_str"):
        bits_str = res.bitstring_str() if callable(res.bitstring_str) else res.bitstring_str
    elif isinstance(res, dict):
        bits_str = res.get("bitstring") or res.get("solution") or ""
    elif hasattr(res, "bitstring"):
        bits_str = res.bitstring
    else:
        raise QuantivexError(f"Unexpected Planck 2 result format: {type(res).__name__}")

    clean_bits = str(bits_str).strip().replace(" ", "")
    if len(clean_bits) < n:
        raise QuantivexError(
            f"Planck 2 returned bitstring of length {len(clean_bits)}, expected {n}."
        )

    x = np.array([int(ch) for ch in clean_bits[:n]], dtype=np.int8)
    energy = problem.evaluate_energy(x)
    return x, energy
