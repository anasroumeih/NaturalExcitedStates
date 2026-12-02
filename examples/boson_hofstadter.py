#!/usr/bin/env python3
"""Tiny, runnable NES example for a fixed-particle bosonic lattice.

The default two-step run is an engineering smoke test, not a converged physics
calculation. Increase the system, network, walkers, and optimization steps for
scientific use, and validate conclusions across seeds and Hilbert-space cutoffs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


CONFIG = {
    "system": {
        "lx": 3,
        "ly": 2,
        "boundary_x": "open",
        "boundary_y": "open",
        "alpha": 1.0 / 3.0,
        "t_x": 1.0,
        "t_y": 1.0,
        "u": 4.0,
        "n_bosons": 1,
        "nmax": 2,
    },
    "network": {
        "kind": "independent_ffn",
        "k": 2,
        "hidden": [8],
        "boson_baseline": True,
    },
    "training": {
        "optimizer": "adam",
        "lr": 1.0e-3,
        "iterations": 2,
        "chains": 4,
        "sweeps": 2,
        "warmup": 2,
        "n_samples": 1,
        "log_every": 1,
        "eval_every": 1,
        "checkpoint_every": 1,
        "seed": 4,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/boson_hofstadter_smoke"),
        help="new output directory (use the CLI's --resume for an existing run)",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument(
        "--evaluate-after",
        choices=("none", "nes", "ritz-exact", "ritz-mc", "all"),
        default="ritz-exact",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="print the embedded configuration and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.show_config:
        print(json.dumps(CONFIG, indent=2))
        return

    # Set precision before importing JAX through nes_bosons.
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    from nes_bosons.cli import main as boson_cli

    with TemporaryDirectory(prefix="nes-boson-example-") as temporary:
        config_path = Path(temporary) / "config.json"
        config_path.write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
        boson_cli(
            [
                "train",
                "--config",
                str(config_path),
                "--run-dir",
                str(args.run_dir),
                "--steps",
                str(args.steps),
                "--seed",
                str(args.seed),
                "--evaluate-after",
                args.evaluate_after,
                "--eval-chains",
                "8",
                "--eval-samples",
                "10",
                "--eval-warmup",
                "10",
                "--eval-sweeps",
                "2",
            ]
        )


if __name__ == "__main__":
    main()

