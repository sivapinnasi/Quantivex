"""Layer-wise sensitivity and distortion estimation."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import torch
import torch.nn as nn

from quantivex.analysis.inspector import QUANTIZABLE_TYPES

PRECISION_BITS: Dict[str, int] = {
    "fp32": 32,
    "fp16": 16,
    "int8": 8,
    "int4": 4,
}


@dataclass
class PrecisionOption:
    """Candidate precision for a single layer."""

    name: str
    bits: int
    storage_bytes: int
    estimated_distortion: float


def _simulate_weight_quantization(weight: torch.Tensor, bits: int) -> torch.Tensor:
    """Simulate symmetric uniform quantization (per-output-channel for >=2D tensors)."""
    if bits >= 32:
        return weight
    if bits == 16:
        return weight.half().float()
    qmax = (1 << (bits - 1)) - 1
    if weight.ndim >= 2:
        reduce_dims = tuple(range(1, weight.ndim))
        max_val = weight.abs().amax(dim=reduce_dims, keepdim=True)
        scale = torch.where(max_val > 0, max_val / qmax, torch.ones_like(max_val))
        q = torch.clamp(torch.round(weight / scale), -qmax, qmax)
        return q * scale
    max_val = weight.abs().max()
    if max_val == 0:
        return weight
    scale = max_val / qmax
    q = torch.clamp(torch.round(weight / scale), -qmax, qmax)
    return q * scale


def estimate_layer_sensitivity(
    model: nn.Module,
    allowed_precisions: List[str],
    calibration_data: Optional[torch.Tensor] = None,
) -> Dict[str, List[PrecisionOption]]:
    """Estimate per-layer distortion and storage cost for each allowed precision.

    When `calibration_data` is provided, measures actual layer-output reconstruction
    error using captured layer inputs. Otherwise falls back to weight-only L2 error.
    """
    options_by_layer: Dict[str, List[PrecisionOption]] = {}
    captured_inputs: Dict[str, torch.Tensor] = {}
    captured_outputs: Dict[str, torch.Tensor] = {}
    hooks = []

    if calibration_data is not None:
        model.eval()
        for name, module in model.named_modules():
            if isinstance(module, QUANTIZABLE_TYPES) and hasattr(module, "weight"):
                layer_name = name or "root"

                def _make_hook(lname: str):
                    def _hook(_mod, inp, out):
                        if inp and isinstance(inp[0], torch.Tensor):
                            captured_inputs[lname] = inp[0].detach()
                            captured_outputs[lname] = out.detach()

                    return _hook

                hooks.append(module.register_forward_hook(_make_hook(layer_name)))

        with torch.no_grad():
            _ = model(calibration_data)
        for h in hooks:
            h.remove()

    for name, module in model.named_modules():
        if not (isinstance(module, QUANTIZABLE_TYPES) and hasattr(module, "weight")):
            continue
        layer_name = name or "root"
        w = module.weight.detach()
        num_params = w.numel()
        layer_options: List[PrecisionOption] = []

        use_act = (
            layer_name in captured_inputs and layer_name in captured_outputs
        )
        x_in = captured_inputs.get(layer_name)
        y_ref = captured_outputs.get(layer_name)

        for prec in allowed_precisions:
            if prec not in PRECISION_BITS:
                raise ValueError(f"Unsupported precision: {prec}")
            bits = PRECISION_BITS[prec]
            storage_bytes = max(1, (num_params * bits) // 8)
            w_q = _simulate_weight_quantization(w, bits)

            if use_act and x_in is not None and y_ref is not None:
                with torch.no_grad():
                    orig_w = module.weight.data
                    module.weight.data = w_q
                    y_q = module(x_in)
                    module.weight.data = orig_w
                denom = float(torch.norm(y_ref).item()) + 1e-12
                distortion = float(torch.norm(y_ref - y_q).item()) / denom
            else:
                denom = float(torch.norm(w).item()) + 1e-12
                distortion = float(torch.norm(w - w_q).item()) / denom

            layer_options.append(
                PrecisionOption(
                    name=prec,
                    bits=bits,
                    storage_bytes=storage_bytes,
                    estimated_distortion=distortion,
                )
            )
        options_by_layer[layer_name] = layer_options

    return options_by_layer
