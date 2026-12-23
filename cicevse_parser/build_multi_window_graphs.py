"""Build CICEVSE2024 HeteroData graphs for supported temporal windows."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from .cicevse_to_heterodata import (
    EDGE_TYPE,
    CICEVSEHeteroGraphParser,
    CICEVSEParserConfig,
    prepare_heterodata_for_export,
)

DEFAULT_WINDOWS = (5.0,)
ALLOWED_WINDOWS = frozenset(DEFAULT_WINDOWS)


def window_tag(window_seconds: float) -> str:
    """Return a filesystem-friendly window label."""

    if float(window_seconds).is_integer():
        return f"{int(window_seconds)}s"
    return f"{str(window_seconds).replace('.', 'p')}s"


def validate_requested_windows(windows: Sequence[float]) -> None:
    invalid = [window for window in windows if round(float(window), 10) not in ALLOWED_WINDOWS]
    if invalid:
        allowed = ", ".join(str(window) for window in DEFAULT_WINDOWS)
        requested = ", ".join(str(window) for window in invalid)
        raise ValueError(
            f"This parser export is restricted to {allowed} second windows; "
            f"unsupported requested window(s): {requested}."
        )


def print_window_summary(window_seconds: float, snapshot_count: int, out_dir: Path) -> None:
    print(f"Window: {float(window_seconds)} s")
    print("Graph exports generated        : 1 combined graph")
    print(f"Total graph snapshots          : {snapshot_count}")
    print(
        "Average snapshots/scenario     : not applicable; inputs are exported as one combined graph"
    )
    print(f"Output directory               : {out_dir}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build CICEVSE2024 HeteroData graph files for supported temporal windows."
    )
    parser.add_argument(
        "--network",
        nargs="+",
        required=True,
        help="Network traffic CSV files, directories, or globs.",
    )
    parser.add_argument(
        "--host", nargs="*", default=[], help="Host event CSV files, directories, or globs."
    )
    parser.add_argument(
        "--power", nargs="*", default=[], help="Power consumption CSV files, directories, or globs."
    )
    parser.add_argument(
        "--out-dir", required=True, help="Directory where graph .pt files will be written."
    )
    parser.add_argument(
        "--prefix", default="cicevse_temporal_heterodata", help="Output filename prefix."
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        type=float,
        default=list(DEFAULT_WINDOWS),
        help="Window sizes in seconds. Defaults to 5.0 and supports only 5.0.",
    )
    parser.add_argument("--chunksize", type=int, default=200_000, help="Rows per pandas CSV chunk.")
    parser.add_argument(
        "--objective",
        choices=("edge", "node", "both"),
        default="both",
        help="Where to attach labels.",
    )
    parser.add_argument(
        "--network-time-col",
        default="bidirectional_first_seen_ms",
        help="Network timestamp column.",
    )
    parser.add_argument(
        "--network-label-col", default="is_attack", help="Network binary label column."
    )
    parser.add_argument(
        "--network-scenario-col",
        default="attack_class",
        help="Network attack/scenario column to exclude from features.",
    )
    parser.add_argument("--host-time-col", default="time", help="Host timestamp/sequence column.")
    parser.add_argument("--power-time-col", default="time", help="Power timestamp column.")
    parser.add_argument(
        "--random-ev-features", action="store_true", help="Use random EV node features."
    )
    parser.add_argument("--ev-feature-dim", type=int, default=1, help="EV node feature dimension.")
    parser.add_argument(
        "--include-mapping-metadata",
        action="store_true",
        help="Store IP/node mappings in the graph metadata. This can be large.",
    )
    parser.add_argument(
        "--metadata-json",
        action="store_true",
        help="Write one JSON metadata file beside each graph.",
    )
    return parser.parse_args(argv)


def build_graph_for_window(
    args: argparse.Namespace, window_seconds: float, out_dir: Path
) -> tuple[Path, int]:
    config = CICEVSEParserConfig(
        window_seconds=window_seconds,
        chunksize=args.chunksize,
        objective=args.objective,
        network_time_col=args.network_time_col,
        network_label_col=args.network_label_col,
        network_scenario_col=args.network_scenario_col,
        host_time_col=args.host_time_col,
        power_time_col=args.power_time_col,
        random_ev_features=args.random_ev_features,
        ev_feature_dim=args.ev_feature_dim,
        include_mapping_metadata=args.include_mapping_metadata,
    )
    parser = CICEVSEHeteroGraphParser(config)
    data = parser.parse(network_paths=args.network, host_paths=args.host, power_paths=args.power)

    tag = window_tag(window_seconds)
    graph_path = out_dir / f"{args.prefix}_{tag}.pt"
    prepare_heterodata_for_export(data)
    snapshot_count = int(data["evse"].num_nodes)
    data.parser_metadata["snapshot_count"] = snapshot_count
    torch.save(data, graph_path)

    if args.metadata_json:
        metadata_path = out_dir / f"{args.prefix}_{tag}_metadata.json"
        metadata = dict(data.parser_metadata)
        metadata["config"] = asdict(config)
        metadata["window_seconds"] = window_seconds
        metadata["snapshot_count"] = snapshot_count
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"{tag}: saved {graph_path} | "
        f"ev={data['ev'].num_nodes}, evse={data['evse'].num_nodes}, "
        f"forward_edges={data[EDGE_TYPE].num_edges}, snapshots={snapshot_count}"
    )
    return graph_path, snapshot_count


def main(argv: Sequence[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    validate_requested_windows(args.windows)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    summaries: list[tuple[float, int]] = []
    for window_seconds in args.windows:
        if window_seconds <= 0:
            raise ValueError(f"Window size must be positive, got {window_seconds}.")
        graph_path, snapshot_count = build_graph_for_window(args, window_seconds, out_dir)
        written.append(graph_path)
        summaries.append((window_seconds, snapshot_count))

    print()
    for idx, (window_seconds, snapshot_count) in enumerate(summaries):
        if idx:
            print("--------------------------------")
        print_window_summary(window_seconds, snapshot_count, out_dir)
    return written


if __name__ == "__main__":
    main()
