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


_PRECISION_TO_GGML: Dict[str, int] = {
    "fp32": 0,   # F32
    "fp16": 1,   # F16
    "int8": 8,   # Q8_0
    "int4": 2,   # Q4_0
}


def export_gguf_file(
    src_path: str | Path,
    dst_path: str | Path,
    policy: Dict[str, object],
) -> Path:
    """Write a new GGUF v3 file with tensor types updated per Quantivex policy."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with open(src, "rb") as f:
        raw = f.read()

    # Parse header + metadata KVs to locate tensor table
    import io
    buf = io.BytesIO(raw)
    magic = buf.read(4)
    if magic != GGUF_MAGIC:
        raise UnsupportedModelError(f"Invalid GGUF file: {src}")
    version, tensor_count, kv_count = struct.unpack("<IQQ", buf.read(20))
    for _ in range(kv_count):
        _read_string(buf)
        vtype = struct.unpack("<I", buf.read(4))[0]
        _skip_value(buf, vtype)

    kv_end = buf.tell()
    out = bytearray(raw[:kv_end])

    for _ in range(tensor_count):
        name = _read_string(buf)
        n_dims = struct.unpack("<I", buf.read(4))[0]
        dims_bytes = buf.read(8 * n_dims)
        ggml_type, offset = struct.unpack("<IQ", buf.read(12))

        if name in policy:
            prec_name = getattr(policy[name], "name", str(policy[name]))
            ggml_type = _PRECISION_TO_GGML.get(prec_name, ggml_type)

        name_bytes = name.encode("utf-8")
        out.extend(struct.pack("<Q", len(name_bytes)) + name_bytes)
        out.extend(struct.pack("<I", n_dims) + dims_bytes)
        out.extend(struct.pack("<IQ", ggml_type, offset))

    # Append remaining tensor data payload
    out.extend(raw[buf.tell():])
    dst.write_bytes(bytes(out))
    return dst
