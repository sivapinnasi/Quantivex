"""End-to-end vertical-slice tests for Quantivex v0.1.0."""

import pytest
import torch
import torch.nn as nn

from quantivex import OptimizationConfig, Quantivex, QuantivexError


def _make_tiny_mlp() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
    )


def test_inspect_and_optimize_all_classical_solvers() -> None:
    model = _make_tiny_mlp()
    qx = Quantivex.from_model(model)

    profile = qx.inspect()
    assert len(profile.layers) == 2
    assert profile.total_params == (16 * 32 + 32 * 8)

    # Budget smaller than FP16, larger than INT4
    budget = profile.total_fp32_bytes // 4  # ~INT8 size

    for opt_name in ("greedy", "simulated_annealing", "exact"):
        res = qx.optimize(
            config=OptimizationConfig(
                allowed_precisions=["fp16", "int8", "int4"],
                memory_budget_bytes=budget,
                optimizer=opt_name,
                seed=42,
            )
        )
        assert res.is_feasible, f"{opt_name} should find a feasible policy"
        assert res.total_bytes <= budget
        # Verify quantized model runs forward pass
        x = torch.randn(4, 16)
        out = res.quantized_model(x)
        assert out.shape == (4, 8)


def test_evaluate_and_export(tmp_path) -> None:
    model = _make_tiny_mlp()
    qx = Quantivex.from_model(model)
    res = qx.optimize(
        config=OptimizationConfig(
            allowed_precisions=["fp16", "int8", "int4"],
            optimizer="simulated_annealing",
        )
    )
    x = torch.randn(8, 16)
    report = res.evaluate(x)
    assert report.output_mse >= 0.0
    assert report.quantized_latency_ms_median > 0.0

    out_dir = res.export(tmp_path / "run-001")
    for fname in (
        "quantized_model.pt",
        "precision-policy.json",
        "metrics.json",
        "run-manifest.json",
        "report.html",
    ):
        assert (out_dir / fname).exists(), f"Missing {fname}"


def test_from_pretrained_and_planck2_guard(tmp_path, monkeypatch) -> None:
    model = _make_tiny_mlp()
    model_path = tmp_path / "saved_model.pt"
    torch.save(model, model_path)

    qx = Quantivex.from_pretrained(model_path)
    assert len(qx.inspect().layers) == 2

    monkeypatch.delenv("OJANVU_API_KEY", raising=False)
    with pytest.raises(QuantivexError, match="OJANVU_API_KEY"):
        qx.optimize(config=OptimizationConfig(optimizer="planck2"))
