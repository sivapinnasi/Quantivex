"""Pure-Python GGUF model inspector for Quantivex (v0.3.0 preview)."""

from pathlib import Path
import struct
from typing import BinaryIO, Dict, List, Tuple

from quantivex.analysis.inspector import LayerInfo, ModelProfile
from quantivex.exceptions import UnsupportedModelError

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
_GGUF_TYPE_SIZES: Dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# Common GGML tensor types
_GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}


def _read_string(f: BinaryIO) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def _skip_value(f: BinaryIO, vtype: int) -> None:
    if vtype in _GGUF_TYPE_SIZES:
        f.seek(_GGUF_TYPE_SIZES[vtype], 1)
    elif vtype == 8:  # STRING
        length = struct.unpack("<Q", f.read(8))[0]
        f.seek(length, 1)
    elif vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        for _ in range(count):
            _skip_value(f, elem_type)
    else:
        raise UnsupportedModelError(f"Unsupported GGUF metadata type id: {vtype}")


def inspect_gguf_file(path: str | Path) -> ModelProfile:
    """Inspect a GGUF file header and tensor table without loading weights."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise UnsupportedModelError(
                f"Invalid GGUF file '{p}': expected magic {GGUF_MAGIC!r}, got {magic!r}."
            )
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise UnsupportedModelError(f"Unsupported GGUF version: {version}")

        for _ in range(kv_count):
            _read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            _skip_value(f, vtype)

        layers: List[LayerInfo] = []
        total_params = 0
        total_fp32_bytes = 0

        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims: Tuple[int, ...] = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, _offset = struct.unpack("<IQ", f.read(12))

            num_params = 1
            for d in dims:
                num_params *= d
            fp32_bytes = num_params * 4
            type_name = _GGML_TYPE_NAMES.get(ggml_type, f"GGML_{ggml_type}")

            layers.append(
                LayerInfo(
                    name=name,
                    module_type=f"GGUF({type_name})",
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
