"""Configuration dataclasses for Quantivex."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class OptimizationConfig:
    """Configuration for mixed-precision optimization."""

    allowed_precisions: List[str] = field(
        default_factory=lambda: ["fp16", "int8", "int4"]
    )
    target: str = "cpu"
    memory_budget_bytes: Optional[int] = None
    max_quality_drop: float = 0.01
    optimizer: str = "simulated_annealing"  # "greedy", "simulated_annealing", "exact", "planck2"
    seed: int = 42
    api_key: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.allowed_precisions:
            raise ValueError("allowed_precisions must not be empty.")
        if self.memory_budget_bytes is not None and self.memory_budget_bytes <= 0:
            raise ValueError("memory_budget_bytes must be positive.")
        if self.max_quality_drop < 0:
            raise ValueError("max_quality_drop must be non-negative.")
