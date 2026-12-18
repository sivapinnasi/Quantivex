"""Real INT8 and INT4 weight packing/unpacking for compact storage."""

from typing import Dict, Tuple
import torch


def pack_tensor(weight: torch.Tensor, bits: int) -> Tuple[torch.Tensor, float]:
    """Quantize and pack a float tensor into uint8/int8 storage.

    - bits == 16: returns float16 tensor, scale=1.0
    - bits == 8:  returns int8 tensor, scale
    - bits == 4:  packs two 4-bit signed values [-7, 7] per uint8 byte, scale
    """
    if bits >= 32:
        return weight.detach().clone(), 1.0
    if bits == 16:
        return weight.detach().half(), 1.0

    w = weight.detach().float()
    qmax = (1 << (bits - 1)) - 1
    max_val = float(w.abs().max().item())
    scale = (max_val / qmax) if max_val > 0 else 1.0
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)

    if bits == 8:
        return q, scale

    if bits == 4:
        flat = q.flatten()
        if flat.numel() % 2 != 0:
            flat = torch.cat([flat, torch.zeros(1, dtype=torch.int8)])
        # Shift [-7, 7] -> [0, 14] to pack 2 nibbles per uint8
        u = (flat + 8).to(torch.uint8)
        packed = (u[0::2] << 4) | (u[1::2] & 0x0F)
        return packed, scale

    raise ValueError(f"Unsupported packing bitwidth: {bits}")


def unpack_tensor(
    packed: torch.Tensor, scale: float, bits: int, shape: Tuple[int, ...]
) -> torch.Tensor:
    """Unpack a packed tensor back to float32 of the original shape."""
    if bits >= 32:
        return packed.float().reshape(shape)
    if bits == 16:
        return packed.float().reshape(shape)
    if bits == 8:
        return (packed.float() * scale).reshape(shape)
    if bits == 4:
        high = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        low = (packed & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([high, low], dim=1).flatten()
        numel = 1
        for d in shape:
            numel *= d
        return (unpacked[:numel].float() * scale).reshape(shape)
    raise ValueError(f"Unsupported packing bitwidth: {bits}")


def pack_state_dict(
    state_dict: Dict[str, torch.Tensor], layer_bits: Dict[str, int]
) -> Dict[str, Dict[str, object]]:
    """Pack a model state_dict according to per-layer bitwidths."""
    packed_dict: Dict[str, Dict[str, object]] = {}
    for key, tensor in state_dict.items():
        layer_name = key.rsplit(".", 1)[0] if "." in key else key
        bits = layer_bits.get(layer_name, 32) if key.endswith(".weight") else 32
        p_tensor, scale = pack_tensor(tensor, bits)
        packed_dict[key] = {
            "data": p_tensor,
            "scale": scale,
            "bits": bits,
            "shape": tuple(tensor.shape),
        }
    return packed_dict
