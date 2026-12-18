"""Optional Qubiton backend for large-scale (>512-var) Hybrid BQM optimization."""

import os
from typing import Optional, Tuple
import numpy as np

from quantivex.exceptions import QuantivexError
from quantivex.optimization.qubo import QUBOProblem


def solve_qubiton(
    problem: QUBOProblem,
    shots: int = 400,
    api_key: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Submit a QUBOProblem via `qubiton.PlanckBackend` (supports Hybrid BQM >512 vars)."""
    resolved_key = api_key or os.environ.get("OJANVU_API_KEY")
    if not resolved_key:
        raise QuantivexError(
            "OJANVU_API_KEY is not set and no api_key was provided for Qubiton."
        )

    try:
        import qubiton as qb  # type: ignore
    except ImportError as exc:
        raise QuantivexError(
            "The optional 'qubiton' package is not installed. "
            "Install it with `pip install qubiton`."
        ) from exc

    qb.configure(api_key=resolved_key, shots=shots)
    backend = qb.PlanckBackend(shots=shots)
    job = backend.submit(problem.Q, name="quantivex-mixed-precision")
    res = job.result(timeout_sec=120)

    n = len(problem.variable_names)
    bits = getattr(res, "bitstring", None) or getattr(res, "solution", None)
    if bits is None and hasattr(res, "get_counts"):
        counts = res.get_counts()
        bits = max(counts, key=counts.get) if counts else None
    if bits is None:
        raise QuantivexError(f"Unexpected Qubiton result format: {type(res).__name__}")

    clean = str(bits).strip().replace(" ", "")
    if len(clean) < n:
        raise QuantivexError(f"Qubiton returned {len(clean)} bits, expected {n}.")

    x = np.array([int(ch) for ch in clean[:n]], dtype=np.int8)
    return x, problem.evaluate_energy(x)
