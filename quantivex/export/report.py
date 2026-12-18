"""Export precision policy, metrics, run manifest, and HTML report."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Dict, Optional
import numpy as np
import torch
import torch.nn as nn

from quantivex.analysis.sensitivity import PrecisionOption
from quantivex.evaluation.metrics import EvaluationReport
from quantivex.models.gguf_adapter import export_gguf_file
from quantivex.quantization.packing import pack_state_dict


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_run_artifacts(
    output_dir: str | Path,
    policy: Dict[str, PrecisionOption],
    quantized_model: Optional[nn.Module],
    optimizer: str,
    total_bytes: int,
    is_feasible: bool,
    eval_report: Optional[EvaluationReport] = None,
    source_gguf_path: Optional[Path] = None,
) -> Path:
    """Export model weights (PyTorch or GGUF), JSON manifests, and an HTML summary report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Save quantized state_dict & real packed INT8/INT4 weights (PyTorch) or GGUF
    if quantized_model is not None:
        weights_path = out / "quantized_model.pt"
        torch.save(quantized_model.state_dict(), weights_path)
        layer_bits = {layer: opt.bits for layer, opt in policy.items()}
        packed_path = out / "packed_model.pt"
        torch.save(pack_state_dict(quantized_model.state_dict(), layer_bits), packed_path)
        artifact_hash = _sha256_file(weights_path)
    elif source_gguf_path is not None:
        gguf_out = export_gguf_file(source_gguf_path, out / "quantized_model.gguf", policy)
        artifact_hash = _sha256_file(gguf_out)
    else:
        artifact_hash = "policy-only"

    # 2. Save precision-policy.json
    policy_data = {
        layer: {
            "precision": opt.name,
            "bits": opt.bits,
            "storage_bytes": opt.storage_bytes,
            "estimated_distortion": opt.estimated_distortion,
        }
        for layer, opt in policy.items()
    }
    (out / "precision-policy.json").write_text(
        json.dumps(policy_data, indent=2), encoding="utf-8"
    )

    # 3. Save metrics.json
    metrics_data: Dict[str, Any] = (
        asdict(eval_report) if eval_report is not None else {}
    )
    (out / "metrics.json").write_text(
        json.dumps(metrics_data, indent=2), encoding="utf-8"
    )

    # 4. Save run-manifest.json
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "optimizer": optimizer,
        "total_bytes": total_bytes,
        "is_feasible": is_feasible,
        "artifact_sha256": artifact_hash,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    (out / "run-manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # 5. Save report.html
    rows = "\n".join(
        f"<tr><td>{layer}</td><td>{opt.name}</td>"
        f"<td>{opt.storage_bytes / 1024:.1f} KB</td>"
        f"<td>{opt.estimated_distortion:.6f}</td></tr>"
        for layer, opt in policy.items()
    )
    mse_str = f"{eval_report.output_mse:.6e}" if eval_report else "Not evaluated"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Quantivex Run Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1f2937; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
  th, td {{ border: 1px solid #d1d5db; padding: 0.5rem 0.75rem; text-align: left; }}
  th {{ background: #f3f4f6; }}
</style></head>
<body>
  <h1>Quantivex Optimization Report</h1>
  <p><strong>Optimizer:</strong> {optimizer} | <strong>Feasible:</strong> {is_feasible} | <strong>Estimated Size:</strong> {total_bytes / 1024:.1f} KB | <strong>Output MSE:</strong> {mse_str}</p>
  <table>
    <thead><tr><th>Layer</th><th>Precision</th><th>Storage</th><th>Est. Distortion</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body></html>
"""
    (out / "report.html").write_text(html, encoding="utf-8")
    return out
