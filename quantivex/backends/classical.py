"""Classical baseline solvers for mixed-precision QUBO optimization."""

from typing import Dict, Optional, Tuple
import numpy as np

from quantivex.analysis.sensitivity import PrecisionOption
from quantivex.exceptions import InfeasibleConstraintsError
from quantivex.optimization.qubo import QUBOProblem, decode_bitstring


def solve_greedy(
    options_by_layer: Dict[str, List[PrecisionOption]]
    if False
    else Dict[str, object],
    memory_budget_bytes: Optional[int] = None,
) -> Tuple[Dict[str, PrecisionOption], int]:
    """Greedy baseline: start with lowest-distortion precision, downgrade until budget met."""
    policy: Dict[str, PrecisionOption] = {}
    for layer, opts in options_by_layer.items():
        # Sort by distortion ascending (highest quality first)
        sorted_opts = sorted(opts, key=lambda o: o.estimated_distortion)
        policy[layer] = sorted_opts[0]

    total_bytes = sum(opt.storage_bytes for opt in policy.values())
    if memory_budget_bytes is None or total_bytes <= memory_budget_bytes:
        return policy, total_bytes

    # Iteratively downgrade the layer with smallest distortion increase per byte saved
    while total_bytes > memory_budget_bytes:
        best_move = None
        best_ratio = float("inf")

        for layer, current_opt in policy.items():
            for candidate in options_by_layer[layer]:
                if candidate.storage_bytes < current_opt.storage_bytes:
                    bytes_saved = current_opt.storage_bytes - candidate.storage_bytes
                    dist_inc = max(
                        0.0,
                        candidate.estimated_distortion
                        - current_opt.estimated_distortion,
                    )
                    ratio = dist_inc / bytes_saved
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_move = (layer, candidate)

        if best_move is None:
            raise InfeasibleConstraintsError(
                f"Cannot meet memory budget of {memory_budget_bytes} bytes "
                f"(minimum possible: {total_bytes} bytes)."
            )
        layer, candidate = best_move
        policy[layer] = candidate
        total_bytes = sum(opt.storage_bytes for opt in policy.values())

    return policy, total_bytes


def solve_simulated_annealing(
    problem: QUBOProblem,
    num_reads: int = 20,
    num_sweeps: int = 200,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Pure-NumPy simulated annealing solver for QUBOProblem."""
    rng = np.random.default_rng(seed)
    n = len(problem.variable_names)
    Q = problem.Q

    best_x = None
    best_energy = float("inf")

    for _ in range(num_reads):
        x = rng.integers(0, 2, size=n, dtype=np.int8)
        energy = problem.evaluate_energy(x)

        for sweep in range(num_sweeps):
            temp = max(0.01, 5.0 * (1.0 - sweep / num_sweeps))
            for i in rng.permutation(n):
                x_new = x.copy()
                x_new[i] = 1 - x_new[i]
                new_energy = problem.evaluate_energy(x_new)
                delta = new_energy - energy
                if delta <= 0 or rng.random() < np.exp(-delta / temp):
                    x = x_new
                    energy = new_energy

        if energy < best_energy:
            best_energy = energy
            best_x = x.copy()

    assert best_x is not None
    return best_x, best_energy


def solve_exact(problem: QUBOProblem) -> Tuple[np.ndarray, float]:
    """Exhaustive enumeration for small QUBO instances (n <= 20)."""
    n = len(problem.variable_names)
    if n > 20:
        raise ValueError(f"Exact solver supports n <= 20 variables, got {n}.")

    best_x = None
    best_energy = float("inf")
    for mask in range(1 << n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.int8)
        energy = problem.evaluate_energy(x)
        if energy < best_energy:
            best_energy = energy
            best_x = x

    assert best_x is not None
    return best_x, best_energy
