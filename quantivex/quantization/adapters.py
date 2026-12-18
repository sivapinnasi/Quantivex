"""Extensible quantization adapter registry (torchao, bitsandbytes, GPTQ, AWQ, ONNX Runtime)."""

from typing import Callable, Dict, List

from quantivex.exceptions import UnsupportedModelError

AdapterFn = Callable[..., object]


def _make_optional_adapter(pkg_name: str, install_hint: str) -> AdapterFn:
    def _adapter(*args: object, **kwargs: object) -> object:
        try:
            mod = __import__(pkg_name)
            return mod
        except ImportError as exc:
            raise UnsupportedModelError(
                f"Optional backend '{pkg_name}' is not installed. "
                f"Install it with `{install_hint}`."
            ) from exc

    return _adapter


_ADAPTER_REGISTRY: Dict[str, AdapterFn] = {
    "torchao": _make_optional_adapter("torchao", "pip install torchao"),
    "bitsandbytes": _make_optional_adapter("bitsandbytes", "pip install bitsandbytes"),
    "autogptq": _make_optional_adapter("auto_gptq", "pip install auto-gptq"),
    "autoawq": _make_optional_adapter("awq", "pip install autoawq"),
    "onnxruntime": _make_optional_adapter("onnxruntime", "pip install onnxruntime"),
}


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
