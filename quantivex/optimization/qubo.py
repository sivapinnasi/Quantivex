"""QUBO formulation for mixed-precision allocation."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from quantivex.analysis.sensitivity import PrecisionOption


@dataclass
class QUBOProblem:
    """Canonical QUBO problem for mixed-precision allocation."""

    variable_names: List[str]
    Q: np.ndarray
    offset: float
    layer_names: List[str]
    options_by_layer: Dict[str, List[PrecisionOption]]
    memory_budget_bytes: Optional[int]

    def evaluate_energy(self, x: np.ndarray) -> float:
        """Evaluate QUBO energy x^T Q x + offset."""
        return float(x @ self.Q @ x + self.offset)


def build_mixed_precision_qubo(
    options_by_layer: Dict[str, List[PrecisionOption]],
    memory_budget_bytes: Optional[int] = None,
    penalty_one_hot: float = 10.0,
    penalty_budget: float = 10.0,
) -> QUBOProblem:
    """Build a QUBO matrix for layer-wise mixed-precision selection."""
    layer_names = list(options_by_layer.keys())
    variable_names: List[str] = []
    index_map: Dict[Tuple[str, str], int] = {}

    for layer in layer_names:
        for opt in options_by_layer[layer]:
            idx = len(variable_names)
            variable_names.append(f"{layer}:{opt.name}")
            index_map[(layer, opt.name)] = idx

    n = len(variable_names)
    Q = np.zeros((n, n), dtype=np.float64)
    offset = 0.0

    # 1. Distortion objective (normalized)
    max_dist = max(
        (opt.estimated_distortion for opts in options_by_layer.values() for opt in opts),
        default=1.0,
    )
    dist_scale = max_dist if max_dist > 0 else 1.0

    for layer in layer_names:
        for opt in options_by_layer[layer]:
            idx = index_map[(layer, opt.name)]
            Q[idx, idx] += opt.estimated_distortion / dist_scale

    # 2. One-hot constraint: penalty_one_hot * (sum_p x_{i,p} - 1)^2
    for layer in layer_names:
        indices = [index_map[(layer, opt.name)] for opt in options_by_layer[layer]]
        offset += penalty_one_hot
        for i in indices:
            Q[i, i] -= penalty_one_hot
            for j in indices:
                if i != j:
                    Q[i, j] += penalty_one_hot

    # 3. Soft memory budget penalty: scaled to 3.0 so exceeding the budget is
    #    penalized relative to normalized distortion (<= 1.0).
    if memory_budget_bytes is not None and memory_budget_bytes > 0:
        for layer in layer_names:
            for opt in options_by_layer[layer]:
                idx = index_map[(layer, opt.name)]
                Q[idx, idx] += 3.0 * (opt.storage_bytes / memory_budget_bytes)

    return QUBOProblem(
        variable_names=variable_names,
        Q=Q,
        offset=offset,
        layer_names=layer_names,
        options_by_layer=options_by_layer,
        memory_budget_bytes=memory_budget_bytes,
    )


def decode_bitstring(
    x: np.ndarray, problem: QUBOProblem
) -> Tuple[Dict[str, PrecisionOption], bool, int]:
    """Decode a binary vector into a precision policy and check feasibility.

    Returns:
        (policy, is_feasible, total_bytes)
    """
    policy: Dict[str, PrecisionOption] = {}
    is_feasible = True
    total_bytes = 0
    cursor = 0

    for layer in problem.layer_names:
        opts = problem.options_by_layer[layer]
        k = len(opts)
        bits = x[cursor : cursor + k]
        cursor += k

        ones = np.where(bits == 1)[0]
        if len(ones) != 1:
            is_feasible = False
            # Fallback to highest-precision option for decoding stability
            chosen = opts[0]
        else:
            chosen = opts[int(ones[0])]

        policy[layer] = chosen
        total_bytes += chosen.storage_bytes

    if (
        problem.memory_budget_bytes is not None
        and total_bytes > problem.memory_budget_bytes
    ):
        is_feasible = False

    return policy, is_feasible, total_bytes
