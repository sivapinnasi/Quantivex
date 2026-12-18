"""Quantivex: Quality-Constrained Intelligent Model Optimization & Hybrid Precision Allocation."""

from quantivex.api import OptimizationResult, Quantivex
from quantivex.config import OptimizationConfig
from quantivex.exceptions import (
    InfeasibleConstraintsError,
    QuantivexError,
    UnsupportedModelError,
)

__version__ = "0.1.2"

__all__ = [
    "__version__",
    "Quantivex",
    "OptimizationResult",
    "OptimizationConfig",
    "QuantivexError",
    "UnsupportedModelError",
    "InfeasibleConstraintsError",
]
