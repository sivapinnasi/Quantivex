"""Unit tests for numerical correctness (NUM-*) and solver validation (SOL-*)."""

import pytest
import torch

from quantivex.analysis.sensitivity import PrecisionOption
from quantivex.backends.classical import solve_exact, solve_greedy, solve_simulated_annealing
from quantivex.exceptions import InfeasibleConstraintsError
from quantivex.optimization.qubo import build_mixed_precision_qubo, decode_bitstring
from quantivex.quantization.packing import pack_tensor, unpack_tensor


def test_num_all_zero_and_odd_int4_packing() -> None:
    # NUM-11: All-zero tensor must not divide by zero
    zeros = torch.zeros(15)
    p8, s8 = pack_tensor(zeros, bits=8)
    u8 = unpack_tensor(p8, s8, bits=8, shape=(15,))
    assert torch.equal(u8, zeros)

    # NUM-13: Odd INT4 element count
    odd = torch.linspace(-1.0, 1.0, steps=15)
    p4, s4 = pack_tensor(odd, bits=4)
    assert p4.numel() == 8  # ceil(15 / 2)
    u4 = unpack_tensor(p4, s4, bits=4, shape=(15,))
    assert u4.shape == (15,)
    assert torch.allclose(odd, u4, atol=0.2)


def test_sol_one_hot_and_infeasible_budget() -> None:
    opts = {
        "layer0": [
            PrecisionOption("fp16", 16, 200, 0.001),
            PrecisionOption("int8", 8, 100, 0.01),
        ],
        "layer1": [
            PrecisionOption("fp16", 16, 200, 0.001),
            PrecisionOption("int8", 8, 100, 0.01),
        ],
    }
    # SOL-03 & SOL-05: Exact solver finds feasible one-hot optimum
    problem = build_mixed_precision_qubo(opts, memory_budget_bytes=250)
    x, _ = solve_exact(problem)
    policy, feasible, total_bytes = decode_bitstring(x, problem)
    assert feasible
    assert total_bytes <= 250
    assert len(policy) == 2

    # SOL-12: Infeasible budget raises InfeasibleConstraintsError in greedy
    with pytest.raises(InfeasibleConstraintsError):
        solve_greedy(opts, memory_budget_bytes=50)
