"""ONNX model inspector for Quantivex (v0.3.0)."""

from pathlib import Path
from typing import List

from quantivex.analysis.inspector import LayerInfo, ModelProfile
from quantivex.exceptions import UnsupportedModelError


def inspect_onnx_file(path: str | Path) -> ModelProfile:
    """Inspect an ONNX model's initializer weights without running inference."""
    try:
        import onnx  # type: ignore
    except ImportError as exc:
        raise UnsupportedModelError(
            "ONNX inspection requires the 'onnx' package. Install with `pip install onnx`."
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ONNX file not found: {p}")

    model = onnx.load(str(p), load_external_data=False)
    layers: List[LayerInfo] = []
    total_params = 0
    total_fp32_bytes = 0

    for init in model.graph.initializer:
        dims = tuple(int(d) for d in init.dims)
        num_params = 1
        for d in dims:
            num_params *= d
        fp32_bytes = num_params * 4
        layers.append(
            LayerInfo(
                name=init.name,
                module_type=f"ONNX(dtype={init.data_type})",
                num_params=num_params,
                weight_shape=dims,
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
