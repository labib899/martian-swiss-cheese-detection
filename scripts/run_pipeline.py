#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from martian_pipeline.runner import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Martian Swiss Cheese reproduction pipeline")
    parser.add_argument(
        "--config",
        default="configs/paper_repro.yaml",
        help="Path to YAML config",
    )
    args = parser.parse_args()

    outputs = run_pipeline(args.config)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
