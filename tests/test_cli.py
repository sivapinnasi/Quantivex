"""CLI smoke tests for Quantivex."""

import torch
import torch.nn as nn

from quantivex.cli.main import main


def test_cli_inspect_and_optimize(tmp_path) -> None:
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    model_path = tmp_path / "tiny.pt"
    torch.save(model, model_path)

    rc_inspect = main(["inspect", str(model_path)])
    assert rc_inspect == 0

    out_dir = tmp_path / "cli-out"
    rc_opt = main(
        [
            "optimize",
            str(model_path),
            "--precisions",
            "fp16,int8,int4",
            "--optimizer",
            "greedy",
            "--output",
            str(out_dir),
        ]
    )
    assert rc_opt == 0
    assert (out_dir / "report.html").exists()
    assert (out_dir / "run-manifest.json").exists()
