"""03. Intermediate/Advanced: Inspect GGUF/ONNX Models & Register Custom Adapters.

This script demonstrates:
  1. Inspecting a GGUF model (e.g., Ollama / llama.cpp) without loading weights into RAM.
  2. Registering and retrieving a custom quantization adapter in Quantivex's registry.
"""

import struct
import tempfile
from pathlib import Path
from quantivex import Quantivex
from quantivex.quantization.adapters import get_adapter, list_adapters, register_adapter


def create_sample_gguf(path: Path) -> None:
    """Create a minimal valid GGUF v3 file for demonstration."""
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 1, 0))  # version=3, 1 tensor, 0 metadata
        name = b"blk.0.attn_q.weight"
        f.write(struct.pack("<Q", len(name)) + name)
        f.write(struct.pack("<IQQIQ", 2, 64, 64, 8, 0))  # 2D (64, 64), Q8_0


def main() -> None:
    # Part A: Inspect a GGUF model
    with tempfile.TemporaryDirectory() as tmp:
        gguf_path = Path(tmp) / "example.gguf"
        create_sample_gguf(gguf_path)

        # Quantivex auto-detects .gguf (and .onnx) from the file extension
        qx = Quantivex.from_pretrained(gguf_path)
        profile = qx.inspect()
        print("GGUF Inspection:")
        print(profile.summary())

    # Part B: Register a custom quantization adapter (e.g., GPTQ / AWQ / SNN hook)
    def my_custom_ptq(model):
        return model

    register_adapter("custom_ptq", my_custom_ptq)
    print("\nRegistered adapters:", list_adapters())
    adapter_fn = get_adapter("custom_ptq")
    print("Retrieved adapter:", adapter_fn.__name__)


if __name__ == "__main__":
    main()
