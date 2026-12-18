"""PyTorch model inspector for Quantivex."""

from dataclasses import dataclass
from typing import List, Tuple
import torch.nn as nn

QUANTIZABLE_TYPES = (nn.Linear, nn.Conv2d, nn.Embedding)


@dataclass
class LayerInfo:
    """Metadata for a single quantizable layer."""

    name: str
    module_type: str
    num_params: int
    weight_shape: Tuple[int, ...]
    fp32_bytes: int


@dataclass
class ModelProfile:
    """Structured inspection summary of a PyTorch model."""

    layers: List[LayerInfo]
    total_params: int
    total_fp32_bytes: int

    def summary(self) -> str:
        lines = [
            f"Quantivex ModelProfile: {len(self.layers)} quantizable layers, "
            f"{self.total_params:,} params, {self.total_fp32_bytes / (1024**2):.2f} MB (FP32)"
        ]
        for layer in self.layers:
            lines.append(
                f"  - {layer.name} ({layer.module_type}): "
                f"shape={layer.weight_shape}, params={layer.num_params:,}, "
                f"fp32={layer.fp32_bytes / 1024:.1f} KB"
            )
        return "\n".join(lines)


def inspect_pytorch_model(model: nn.Module) -> ModelProfile:
    """Inspect a PyTorch nn.Module and return a ModelProfile."""
    layers: List[LayerInfo] = []
    total_params = 0
    total_fp32_bytes = 0

    for name, module in model.named_modules():
        if isinstance(module, QUANTIZABLE_TYPES) and hasattr(module, "weight"):
            w = module.weight
            num_params = w.numel()
            fp32_bytes = num_params * 4
            layers.append(
                LayerInfo(
                    name=name or "root",
                    module_type=type(module).__name__,
                    num_params=num_params,
                    weight_shape=tuple(w.shape),
                    fp32_bytes=fp32_bytes,
                )
            )
            total_params += num_params
            total_fp32_bytes += fp32_bytes

    return ModelProfile(
        layers=layers,
        total_params=total_params,
        total_fp32_bytes=total_fp32_bytes,
    )
