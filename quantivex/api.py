"""High-level Python SDK entry point for Quantivex."""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional
import torch
import torch.nn as nn

from quantivex.analysis.inspector import ModelProfile, inspect_pytorch_model
from quantivex.analysis.sensitivity import (
    PRECISION_BITS,
    PrecisionOption,
    _simulate_weight_quantization,
    estimate_layer_sensitivity,
)
from quantivex.backends.classical import (
    solve_exact,
    solve_greedy,
    solve_simulated_annealing,
)
from quantivex.backends.planck2 import solve_planck2
from quantivex.backends.qubiton_backend import solve_qubiton
from quantivex.config import OptimizationConfig
from quantivex.evaluation.metrics import EvaluationReport, evaluate_models
from quantivex.exceptions import UnsupportedModelError
from quantivex.export.report import export_run_artifacts
from quantivex.models.gguf_adapter import inspect_gguf_file
from quantivex.models.onnx_adapter import inspect_onnx_file
from quantivex.optimization.qubo import build_mixed_precision_qubo, decode_bitstring


@dataclass
class OptimizationResult:
    """Result of a Quantivex mixed-precision optimization run."""

    policy: Dict[str, PrecisionOption]
    total_bytes: int
    is_feasible: bool
    optimizer: str
    quantized_model: Optional[nn.Module]
    original_model: Optional[nn.Module]
    source_gguf_path: Optional[Path] = None
    eval_report: Optional[EvaluationReport] = field(default=None, init=False)

    def evaluate(
        self,
        inputs: torch.Tensor,
        metric_fn: Optional[Callable[[torch.Tensor], float]] = None,
    ) -> EvaluationReport:
        """Evaluate output MSE and latency against the original model."""
        if self.original_model is None or self.quantized_model is None:
            raise UnsupportedModelError(
                "evaluate() is only supported for in-memory PyTorch models."
            )
        self.eval_report = evaluate_models(
            self.original_model, self.quantized_model, inputs, metric_fn=metric_fn
        )
        return self.eval_report

    def export(self, output_dir: str | Path) -> Path:
        """Export quantized weights, JSON manifests, and HTML report."""
        return export_run_artifacts(
            output_dir=output_dir,
            policy=self.policy,
            quantized_model=self.quantized_model,
            optimizer=self.optimizer,
            total_bytes=self.total_bytes,
            is_feasible=self.is_feasible,
            eval_report=self.eval_report,
            source_gguf_path=self.source_gguf_path,
        )

    def summary(self) -> str:
        lines = [
            f"Quantivex OptimizationResult (optimizer={self.optimizer}, "
            f"feasible={self.is_feasible}, total={self.total_bytes / 1024:.1f} KB):"
        ]
        for layer, opt in self.policy.items():
            lines.append(
                f"  - {layer}: {opt.name} ({opt.storage_bytes / 1024:.1f} KB, "
                f"est_distortion={opt.estimated_distortion:.4f})"
            )
        return "\n".join(lines)


def _apply_policy_to_model(
    model: nn.Module, policy: Dict[str, PrecisionOption]
) -> nn.Module:
    """Return a copy of the model with simulated quantized weights applied."""
    q_model = copy.deepcopy(model)
    for name, module in q_model.named_modules():
        layer_name = name or "root"
        if layer_name in policy and hasattr(module, "weight"):
            bits = policy[layer_name].bits
            with torch.no_grad():
                module.weight.copy_(_simulate_weight_quantization(module.weight, bits))
    return q_model


class Quantivex:
    """Main Quantivex orchestrator."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        framework: str = "pytorch",
        model_path: Optional[Path] = None,
    ) -> None:
        if framework not in ("pytorch", "gguf", "onnx"):
            raise UnsupportedModelError(
                f"Framework '{framework}' is not supported (use 'pytorch', 'gguf', or 'onnx')."
            )
        if framework == "pytorch" and not isinstance(model, nn.Module):
            raise UnsupportedModelError("Expected a torch.nn.Module instance.")
        self.model = model
        self.framework = framework
        self.model_path = model_path

    @classmethod
    def from_model(cls, model: nn.Module, framework: str = "pytorch") -> "Quantivex":
        """Create a Quantivex instance from an in-memory PyTorch model."""
        return cls(model=model, framework=framework)

    @classmethod
    def from_pretrained(
        cls, model_path: str | Path, framework: Optional[str] = None
    ) -> "Quantivex":
        """Load a saved PyTorch (.pt/.pth) or GGUF (.gguf) model from a local path."""
        p = Path(model_path)
        suffix = p.suffix.lower()
        fw = framework or (
            "gguf" if suffix == ".gguf" else "onnx" if suffix == ".onnx" else "pytorch"
        )
        if fw in ("gguf", "onnx"):
            return cls(model=None, framework=fw, model_path=p)
        if fw != "pytorch":
            raise UnsupportedModelError(
                f"Framework '{fw}' is not supported (use 'pytorch', 'gguf', or 'onnx')."
            )
        model = torch.load(p, weights_only=False)
        return cls(model=model, framework="pytorch", model_path=p)

    def inspect(self) -> ModelProfile:
        """Inspect model layers, parameter counts, and FP32 sizes."""
        if self.framework == "gguf":
            assert self.model_path is not None
            return inspect_gguf_file(self.model_path)
        if self.framework == "onnx":
            assert self.model_path is not None
            return inspect_onnx_file(self.model_path)
        assert self.model is not None
        return inspect_pytorch_model(self.model)

    def optimize(
        self,
        config: Optional[OptimizationConfig] = None,
        calibration_data: Optional[torch.Tensor] = None,
    ) -> OptimizationResult:
        """Run sensitivity analysis, precision optimization, and weight quantization."""
        cfg = config or OptimizationConfig()
        if self.framework == "gguf":
            profile = self.inspect()
            options_by_layer = {}
            for layer in profile.layers[:20]:  # cap to keep QUBO tractable
                opts = []
                for prec in cfg.allowed_precisions:
                    bits = PRECISION_BITS[prec]
                    storage = max(1, (layer.num_params * bits) // 8)
                    dist = {32: 0.0, 16: 0.001, 8: 0.01, 4: 0.08}[bits]
                    opts.append(PrecisionOption(prec, bits, storage, dist))
                options_by_layer[layer.name] = opts
        else:
            assert self.model is not None
            options_by_layer = estimate_layer_sensitivity(
                self.model,
                allowed_precisions=cfg.allowed_precisions,
                calibration_data=calibration_data,
            )

        if cfg.optimizer == "greedy":
            policy, total_bytes = solve_greedy(
                options_by_layer, memory_budget_bytes=cfg.memory_budget_bytes
            )
            is_feasible = True
        elif cfg.optimizer in ("simulated_annealing", "exact", "planck2", "qubiton"):
            problem = build_mixed_precision_qubo(
                options_by_layer, memory_budget_bytes=cfg.memory_budget_bytes
            )
            if cfg.optimizer == "exact":
                best_x, _ = solve_exact(problem)
            elif cfg.optimizer == "planck2":
                best_x, _ = solve_planck2(problem, api_key=cfg.api_key)
            elif cfg.optimizer == "qubiton":
                best_x, _ = solve_qubiton(problem, api_key=cfg.api_key)
            else:
                best_x, _ = solve_simulated_annealing(problem, seed=cfg.seed)
            policy, is_feasible, total_bytes = decode_bitstring(best_x, problem)
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

        q_model = (
            _apply_policy_to_model(self.model, policy)
            if self.model is not None
            else None
        )
        return OptimizationResult(
            policy=policy,
            total_bytes=total_bytes,
            is_feasible=is_feasible,
            optimizer=cfg.optimizer,
            quantized_model=q_model,
            original_model=self.model,
            source_gguf_path=self.model_path if self.framework == "gguf" else None,
        )
