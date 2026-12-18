"""Extensible quantization adapter registry (GPTQ, AWQ, SmoothQuant, ONNX, SNN)."""

from typing import Callable, Dict, List

from quantivex.exceptions import UnsupportedModelError

AdapterFn = Callable[..., object]

_ADAPTER_REGISTRY: Dict[str, AdapterFn] = {}


def register_adapter(name: str, fn: AdapterFn) -> None:
    """Register a custom quantization or framework adapter."""
    _ADAPTER_REGISTRY[name.lower()] = fn


def list_adapters() -> List[str]:
    """Return sorted list of registered adapter names."""
    return sorted(_ADAPTER_REGISTRY.keys())


def get_adapter(name: str) -> AdapterFn:
    """Retrieve a registered adapter by name."""
    key = name.lower()
    if key not in _ADAPTER_REGISTRY:
        raise UnsupportedModelError(
            f"Adapter '{name}' is not registered. "
            f"Available adapters: {list_adapters() or 'none'}."
        )
    return _ADAPTER_REGISTRY[key]
