"""Reproduce paired comparisons of GATv2 with and without the power rule."""

import argparse
import json
from pathlib import Path

from .benchmark import SEEDS
from .train import arguments, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, default=Path("data/Graphs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in SEEDS:
        print(f"Training GATv2 and power fallback with seed {seed}", flush=True)
        config = arguments(
            [
                "--graphs",
                str(args.graphs),
                "--seed",
                str(seed),
                "--output",
                str(args.output / str(seed)),
                "--power-fallback",
            ]
        )
        results.append(run(config))
    (args.output / "paired.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
