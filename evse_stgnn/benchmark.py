"""Repeat the validation-selected experiment and collect aggregate metrics."""

import argparse
import json
from pathlib import Path

from .models import MODELS
from .train import arguments, run

SEEDS = (42, 43, 44)
COVERAGES = ("observed", "common")


def run_suite(graphs: Path, output: Path, seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in seeds:
        for coverage in COVERAGES:
            for model in MODELS:
                folder = output / f"{model}-{coverage}-{seed}"
                print(f"Running {folder.name}", flush=True)
                args = arguments(
                    [
                        "--graphs",
                        str(graphs),
                        "--model",
                        model,
                        "--coverage",
                        coverage,
                        "--seed",
                        str(seed),
                        "--output",
                        str(folder),
                    ]
                )
                results.append(run(args))
    (output / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, default=Path("data/Graphs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_suite(args.graphs, args.output)


if __name__ == "__main__":
    main()
