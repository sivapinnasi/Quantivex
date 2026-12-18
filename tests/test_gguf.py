"""Tests for GGUF model inspection."""

import struct
from pathlib import Path

from quantivex import OptimizationConfig, Quantivex
from quantivex.cli.main import main


def _write_minimal_gguf(path: Path) -> None:
    """Write a minimal valid GGUF v3 file with 1 metadata KV and 2 tensors."""
    with open(path, "wb") as f:
        # Header: magic, version=3, tensor_count=2, kv_count=1
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 2, 1))

        # Metadata KV: key="general.architecture", type=8 (STRING), val="llama"
        key = b"general.architecture"
        val = b"llama"
        f.write(struct.pack("<Q", len(key)) + key)
        f.write(struct.pack("<I", 8))
        f.write(struct.pack("<Q", len(val)) + val)

        # Tensor 1: "blk.0.attn_q.weight", 2D (64, 64), type=8 (Q8_0)
        t1 = b"blk.0.attn_q.weight"
        f.write(struct.pack("<Q", len(t1)) + t1)
        f.write(struct.pack("<IQQIQ", 2, 64, 64, 8, 0))

        # Tensor 2: "blk.0.ffn_gate.weight", 2D (256, 64), type=2 (Q4_0)
        t2 = b"blk.0.ffn_gate.weight"
        f.write(struct.pack("<Q", len(t2)) + t2)
        f.write(struct.pack("<IQQIQ", 2, 256, 64, 2, 4096))


def test_gguf_inspect_sdk_and_cli(tmp_path) -> None:
    gguf_path = tmp_path / "tiny_ollama.gguf"
    _write_minimal_gguf(gguf_path)

    qx = Quantivex.from_pretrained(gguf_path)
    profile = qx.inspect()
    assert len(profile.layers) == 2
    assert profile.layers[0].module_type == "GGUF(Q8_0)"
    assert profile.layers[1].module_type == "GGUF(Q4_0)"
    assert profile.total_params == (64 * 64 + 256 * 64)

    assert main(["inspect", str(gguf_path)]) == 0

    res = qx.optimize(config=OptimizationConfig(optimizer="greedy"))
    assert res.is_feasible
    out_dir = res.export(tmp_path / "gguf-out")
    assert (out_dir / "precision-policy.json").exists()
    assert (out_dir / "report.html").exists()
    assert (out_dir / "quantized_model.gguf").exists()
    reloaded = Quantivex.from_pretrained(out_dir / "quantized_model.gguf").inspect()
    assert len(reloaded.layers) == 2
