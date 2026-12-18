"""CLI entry point for Quantivex."""

import argparse
import sys
from typing import List, Optional
import torch

from quantivex import OptimizationConfig, Quantivex, __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantivex",
        description="Quantivex: Quality-Constrained Intelligent Model Optimization SDK",
    )
    parser.add_argument(
        "--version", action="version", version=f"quantivex {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect a PyTorch model file")
    p_inspect.add_argument("model_path", help="Path to saved PyTorch nn.Module (.pt)")

    # optimize
    p_opt = sub.add_parser("optimize", help="Optimize mixed-precision policy")
    p_opt.add_argument("model_path", help="Path to saved PyTorch nn.Module (.pt)")
    p_opt.add_argument(
        "--precisions",
        default="fp16,int8,int4",
        help="Comma-separated allowed precisions (default: fp16,int8,int4)",
    )
    p_opt.add_argument(
        "--memory-budget",
        type=int,
        default=None,
        help="Memory budget in bytes (optional)",
    )
    p_opt.add_argument(
        "--optimizer",
        default="simulated_annealing",
        choices=["greedy", "simulated_annealing", "exact", "planck2"],
        help="Optimization solver backend",
    )
    p_opt.add_argument(
        "--output",
        default="quantivex-output",
        help="Output directory for exported artifacts",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    qx = Quantivex.from_pretrained(args.model_path)

    if args.command == "inspect":
        print(qx.inspect().summary())
        return 0

    if args.command == "optimize":
        precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
        cfg = OptimizationConfig(
            allowed_precisions=precisions,
            memory_budget_bytes=args.memory_budget,
            optimizer=args.optimizer,
        )
        res = qx.optimize(config=cfg)
        print(res.summary())
        out_dir = res.export(args.output)
        print(f"Exported artifacts to: {out_dir}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
