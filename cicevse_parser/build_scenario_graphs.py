"""Build per-scenario CICEVSE2024 graphs from separate network CSV files.

This workflow is for the original 31 network CSVs organized by scenario/state.
Each network file is processed independently so temporal windows reset at file
boundaries and cannot bleed across scenarios.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .cicevse_to_heterodata import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_ID,
    EDGE_TYPE,
    WINDOW_COL,
    CICEVSEHeteroGraphParser,
    CICEVSEParserConfig,
    add_reverse_edges,
    canonical_attack_class,
    canonicalize_column,
    canonicalize_columns,
    coerce_timestamp_seconds,
    highest_priority_attack_class,
    infer_timestamp_column,
    numeric_like_columns,
    resolve_input_paths,
    sort_evse_nodes,
)

DEFAULT_WINDOWS = (5.0,)
ALLOWED_WINDOWS = frozenset(DEFAULT_WINDOWS)
ALIGNED_TIME_COL = "__aligned_time_s"
TIMESTAMP_ATTR_NAME = "timestamp"
DEFAULT_HOST_FEATURE_CANDIDATES = (
    "instructions",
    "cache-misses",
    "cache-references",
    "cpu-cycles",
    "cpu_cycles",
    "context-switches",
    "cpu-migrations",
    "page-faults",
    "branch-misses",
    "branch-load-misses",
    "kmem_kfree",
    "kmem_kmalloc",
    "kmem_kmem_cache_alloc",
    "kmem_kmem_cache_free",
    "net_net_dev_xmit",
    "net_netif_receive_skb",
)
DEFAULT_POWER_FEATURE_CANDIDATES = (
    "shunt_voltage",
    "shunt_voltage_mV",
    "bus_voltage",
    "bus_voltage_V",
    "current_mA",
    "power_mW",
    "power_mw",
)


TEMPORAL_NEXT_EDGE_TYPE = ("evse", "next", "evse")
TEMPORAL_PREV_EDGE_TYPE = ("evse", "prev", "evse")
WINDOW_ID_COL = "__window_id"
WINDOW_START_SECONDS_COL = "__window_start_seconds"
HOST_POWER_ONLY_CLASSES = ("Backdoor", "Cryptojacking", "Benign")
HOST_POWER_ONLY_STATES = ("charging", "idle")
TRIM_ENV_TO_NETWORK_HORIZON_DEFAULT = True
ENV_CONTEXT_MARGIN_SECONDS_DEFAULT = 60.0
MAX_ENV_DURATION_RATIO_TO_NETWORK_DEFAULT = 3.0
MAX_COMPLETE_WINDOW_COUNT = 100_000
MAX_GRAPH_SNAPSHOT_COUNT = 100_000
MAX_HOST_POWER_CARRY_FORWARD_SECONDS_DEFAULT = 10.0


@dataclass
class NetworkFeatureSchema:
    numeric_feature_columns: list[str]
    categorical_source_columns: list[str]
    onehot_feature_columns: list[str]

    @property
    def edge_attr_columns_after_export(self) -> list[str]:
        return self.numeric_feature_columns + self.onehot_feature_columns

    @property
    def edge_attr_columns_before_timestamp_drop(self) -> list[str]:
        return self.edge_attr_columns_after_export + [TIMESTAMP_ATTR_NAME]

    def to_json_dict(self) -> dict:
        return {
            "numeric_feature_columns": self.numeric_feature_columns,
            "categorical_source_columns": self.categorical_source_columns,
            "onehot_feature_columns": self.onehot_feature_columns,
            "edge_attr_columns": self.edge_attr_columns_after_export,
            "edge_attr_dim": len(self.edge_attr_columns_after_export),
            "edge_attr_columns_before_timestamp_drop": self.edge_attr_columns_before_timestamp_drop,
            "schema_note": "fixed additive NFStream fields, shared across scenarios",
        }


@dataclass
class ExportValidationState:
    expected_evse_feature_columns: list[str] | None = None
    expected_edge_attr_columns: list[str] | None = None
    expected_node_types: list[str] | None = None
    expected_edge_types: list[tuple[str, str, str]] | None = None
    node_feature_dims: dict[str, int] | None = None
    edge_feature_dims: dict[tuple[str, str, str], int] | None = None
    edge_dims_found: set[int] | None = None
    graphs_exported: int = 0

    def __post_init__(self) -> None:
        if self.node_feature_dims is None:
            self.node_feature_dims = {}
        if self.edge_feature_dims is None:
            self.edge_feature_dims = {}
        if self.edge_dims_found is None:
            self.edge_dims_found = set()


def window_tag(window_seconds: float) -> str:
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


def make_window_summary_payload(
    windows: Sequence[float],
    window_summaries: dict[float, dict[str, float]],
    out_dir: Path,
) -> dict[str, dict[str, float | str]]:
    payload: dict[str, dict[str, float | str]] = {}
    for window_seconds in windows:
        summary = window_summaries.get(float(window_seconds), {"scenarios": 0, "snapshots": 0})
        scenarios = int(summary.get("scenarios", 0))
        snapshots = int(summary.get("snapshots", 0))
        payload[window_tag(window_seconds)] = {
            "window_seconds": float(window_seconds),
            "scenarios_generated": scenarios,
            "total_graph_snapshots": snapshots,
            "average_snapshots_per_scenario": (snapshots / scenarios) if scenarios else 0.0,
            "output_directory": str(out_dir),
        }
    return payload


def print_window_summaries(
    windows: Sequence[float],
    window_summaries: dict[float, dict[str, float]],
    out_dir: Path,
) -> None:
    for idx, summary in enumerate(
        make_window_summary_payload(windows, window_summaries, out_dir).values()
    ):
        if idx:
            print("--------------------------------")
        print(f"Window: {summary['window_seconds']} s")
        print(f"Scenarios generated            : {summary['scenarios_generated']}")
        print(f"Total graph snapshots          : {summary['total_graph_snapshots']}")
        print(f"Average snapshots/scenario     : {summary['average_snapshots_per_scenario']:.2f}")
        print(f"Output directory               : {summary['output_directory']}")


def _ordered_unique(values: Sequence[object]) -> list[object]:
    seen: set[object] = set()
    ordered: list[object] = []
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered


def _deduplicate_columns(df: pd.DataFrame, source_name: str, *, context: str = "") -> pd.DataFrame:
    """Keep one copy of exact duplicate columns, with explicit diagnostics."""

    duplicate_names = _ordered_unique(df.columns[df.columns.duplicated()].tolist())
    if not duplicate_names:
        return df

    prefix = f"{source_name}"
    if context:
        prefix = f"{prefix} ({context})"
    print(f"[WARN] Duplicate columns found in {prefix}: {duplicate_names}")

    for name in duplicate_names:
        block = df.loc[:, df.columns == name]
        first = block.iloc[:, 0]
        identical = all(first.equals(block.iloc[:, idx]) for idx in range(1, block.shape[1]))
        if identical:
            print(
                f"[INFO] Duplicate column {name!r} in {prefix} has identical values; keeping first occurrence."
            )
        else:
            diagnostics = []
            for idx in range(block.shape[1]):
                series = block.iloc[:, idx]
                diagnostics.append(
                    {
                        "occurrence": idx + 1,
                        "non_null": int(series.notna().sum()),
                        "unique_non_null": int(series.dropna().astype(str).nunique()),
                    }
                )
            print(
                f"[WARN] Duplicate column {name!r} in {prefix} has differing values; keeping first occurrence. Diagnostics: {diagnostics}"
            )

    return df.loc[:, ~df.columns.duplicated()].copy()


def _get_single_column(df: pd.DataFrame, col: str, *, context: str = "") -> pd.Series:
    """Return one Series for a required column, even if duplicated columns leaked in."""

    if col not in df.columns:
        available = list(map(str, df.columns[:40]))
        where = f" in {context}" if context else ""
        raise ValueError(
            f"[ERROR] Missing required column {col!r}{where}. Available columns include: {available}"
        )

    data = df[col]
    if isinstance(data, pd.DataFrame):
        where = f" in {context}" if context else ""
        print(
            f"[WARN] Expected one column named {col!r}{where}, but duplicate columns were found. "
            f"Using the first occurrence. To inspect: df.loc[:, df.columns == {col!r}].head()."
        )
        return data.iloc[:, 0]
    return data


def _read_csv_with_diagnostics(path: Path, *, context: str, **kwargs) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False, **kwargs)
    print(f"[INFO] Loaded {context}: {path.name} | shape={raw.shape} | columns={len(raw.columns)}")
    raw = _deduplicate_columns(raw, path.name, context=f"{context} raw headers")
    canonical = canonicalize_columns(raw)
    canonical = _deduplicate_columns(canonical, path.name, context=f"{context} canonical headers")
    if len(canonical.columns) != len(raw.columns):
        print(f"[INFO] Canonicalized {path.name}: columns={len(canonical.columns)}")
    return canonical


def _print_label_summary(
    df: pd.DataFrame, source_name: str, *, label_columns: Sequence[str]
) -> None:
    present = [col for col in label_columns if col in df.columns]
    print(f"[INFO] Detected label columns for {source_name}: {present or 'none'}")
    if "canonical_attack_class" in df.columns:
        counts = (
            _get_single_column(
                df, "canonical_attack_class", context=f"{source_name} canonical labels"
            )
            .value_counts(dropna=False)
            .to_dict()
        )
        print(f"[INFO] Unique canonical labels and counts for {source_name}: {counts}")
    if present:
        summaries = {}
        for col in present:
            series = _get_single_column(df, col, context=f"{source_name} label summary")
            summaries[col] = (
                series.dropna().astype(str).str.strip().value_counts().head(12).to_dict()
            )
        print(f"[INFO] Raw label mapping summary for {source_name}: {summaries}")


def _repair_malformed_hpc_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Repair the EVSE-B HPC combined CSV section with shifted Backdoor labels."""

    out = df.copy()
    needed = {"unnamed_911", "unnamed_912", "unnamed_913", "unnamed_914", "interface"}
    if not needed.issubset(set(out.columns)):
        return out
    unnamed_911 = _get_single_column(out, "unnamed_911", context="HPC malformed row repair")
    interface = _get_single_column(out, "interface", context="HPC malformed row repair")
    shifted = (
        unnamed_911.notna()
        & unnamed_911.astype(str).str.strip().ne("")
        & interface.astype(str).str.strip().str.lower().isin(["charging", "idle"])
    )
    if not shifted.any():
        return out
    if "state" not in out.columns:
        out["state"] = np.nan
    if "attack" not in out.columns:
        out["attack"] = np.nan
    if "scenario" not in out.columns:
        out["scenario"] = np.nan
    if "label" not in out.columns:
        out["label"] = np.nan
    out.loc[shifted, "state"] = out.loc[shifted, "interface"]
    out.loc[shifted, "attack"] = out.loc[shifted, "unnamed_911"]
    out.loc[shifted, "scenario"] = out.loc[shifted, "unnamed_912"]
    out.loc[shifted, "label"] = out.loc[shifted, "unnamed_913"]
    out.loc[shifted, "interface"] = out.loc[shifted, "unnamed_914"]
    print(f"Repaired malformed HPC/kernel shifted-label rows: {int(shifted.sum())}")
    return out


def _drop_garbage_combined_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.dropna(how="all").copy()
    if "state" in out.columns:
        state_values = _get_single_column(
            out, "state", context="drop repeated combined CSV headers"
        )
        repeated_header = state_values.astype(str).str.strip().str.lower().eq("state")
        # A second HPC header can be shifted relative to the first.
        shifted_header = state_values.astype(str).str.startswith("writeback:", na=False)
        out = out.loc[~(repeated_header | shifted_header)].dropna(subset=["state"]).copy()
    return out


def _row_attack_class(row: pd.Series) -> str:
    candidates = []
    for column in ("attack", "scenario", "attack_group", "label"):
        if column in row.index:
            candidates.append(row[column])
    known = [canonical_attack_class(v) for v in candidates if pd.notna(v) and str(v).strip()]
    if not any(name in CANONICAL_CLASS_NAMES for name in known):
        return "Unknown"
    return highest_priority_attack_class(known)


def _add_canonical_attack_column(
    df: pd.DataFrame, source_name: str, allow_unknown: bool = False
) -> pd.DataFrame:
    out = _deduplicate_columns(df.copy(), source_name, context="before canonical label mapping")
    if out.empty:
        out["canonical_attack_class"] = []
        return out
    label_cols = [
        col for col in ("attack", "scenario", "attack_group", "label") if col in out.columns
    ]
    if not label_cols:
        raise ValueError(f"No label fields in {source_name}")
    groups = out.groupby(label_cols, dropna=False, sort=False).ngroup()
    unique = out.loc[~groups.duplicated(), label_cols]
    lookup = dict(enumerate(unique.apply(_row_attack_class, axis=1)))
    out["canonical_attack_class"] = groups.map(lookup)
    if "canonical_attack_class" in out and label_cols:
        label_frame = pd.DataFrame(
            {
                col: _get_single_column(out, col, context=f"{source_name} label canonicalization")
                for col in label_cols
            },
            index=out.index,
        )
        unknown_mask = _get_single_column(
            out, "canonical_attack_class", context=f"{source_name} canonical labels"
        ).eq("Unknown")
        unknown_rows = label_frame.loc[unknown_mask].astype(str)
        unknown = sorted(
            {"|".join(str(value) for value in row) for row in unknown_rows.to_numpy(dtype=object)}
        )
    else:
        unknown = []
    _print_label_summary(out, source_name, label_columns=label_cols)
    if unknown:
        known = ", ".join(CANONICAL_CLASS_NAMES)
        message = (
            f"[ERROR] Unknown labels found in {source_name}: {unknown[:25]}. "
            f"Known canonical labels: {known}. Rerun with --allow-unknown-labels only for debugging/auditing."
        )
        if allow_unknown:
            print("[WARN]", message)
        else:
            raise ValueError(message)
    return out


def _count_csv_rows(path: Path) -> int:
    try:
        return int(
            sum(len(chunk) for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False))
        )
    except pd.errors.EmptyDataError:
        return 0


def _audit_row(
    stage: str,
    source: str,
    class_name: str,
    count: int,
    scenario: str = "",
    state: str = "",
    notes: str = "",
) -> dict[str, object]:
    return {
        "stage": stage,
        "source": source,
        "scenario": scenario,
        "state": state,
        "class": class_name,
        "count": int(count),
        "notes": notes,
    }


def _append_class_counts(
    audit_rows: list[dict[str, object]],
    stage: str,
    source: str,
    counts: Counter,
    scenario: str = "",
    state: str = "",
    notes: str = "",
) -> None:
    for class_name in CANONICAL_CLASS_NAMES + ["Unknown"]:
        value = int(counts.get(class_name, 0))
        audit_rows.append(_audit_row(stage, source, class_name, value, scenario, state, notes))


def _window_id_from_seconds(seconds: pd.Series, window_seconds: float) -> pd.Series:
    """Return integer floor-based window ids for scenario-local elapsed seconds."""
    numeric = pd.to_numeric(seconds, errors="coerce")
    return pd.Series(
        np.floor(numeric / float(window_seconds)), index=seconds.index, dtype="float64"
    )


def _with_window_ids(frame: pd.DataFrame, window_seconds: float) -> pd.DataFrame:
    out = frame.copy()
    ids = _window_id_from_seconds(
        _get_single_column(out, ALIGNED_TIME_COL, context="window id creation"), window_seconds
    )
    valid = ids.notna() & np.isfinite(ids)
    out = out.loc[valid].copy()
    out[WINDOW_ID_COL] = ids.loc[valid].astype("int64")
    out[WINDOW_START_SECONDS_COL] = out[WINDOW_ID_COL].astype("float64") * float(window_seconds)
    out[WINDOW_COL] = out[WINDOW_START_SECONDS_COL]
    return out


def _multimodal_window_labels(
    network_df: pd.DataFrame,
    host_df: pd.DataFrame,
    power_df: pd.DataFrame,
    scenario: str,
    window_seconds: float,
) -> pd.DataFrame:
    frames = []

    def add_modality(frame: pd.DataFrame, modality: str, fallback_class: str = "Benign") -> None:
        if frame.empty or ALIGNED_TIME_COL not in frame.columns:
            return
        tmp = _with_window_ids(frame, window_seconds)
        if tmp.empty:
            return
        if "canonical_attack_class" not in tmp.columns:
            tmp["canonical_attack_class"] = fallback_class
        labels = _get_single_column(
            tmp, "canonical_attack_class", context=f"{modality} label windows"
        )
        grouped = (
            pd.DataFrame({WINDOW_ID_COL: tmp[WINDOW_ID_COL], "label": labels})
            .groupby(WINDOW_ID_COL, sort=True)["label"]
            .agg(lambda values: highest_priority_attack_class(list(values)))
            .rename(f"{modality}_label")
            .reset_index()
        )
        grouped[WINDOW_START_SECONDS_COL] = grouped[WINDOW_ID_COL].astype("float64") * float(
            window_seconds
        )
        grouped[WINDOW_COL] = grouped[WINDOW_START_SECONDS_COL]
        frames.append(grouped)

    add_modality(
        network_df.assign(canonical_attack_class=canonical_attack_class(scenario)),
        "network",
        canonical_attack_class(scenario),
    )
    add_modality(host_df, "host")
    add_modality(power_df, "power")
    if not frames:
        return pd.DataFrame(
            columns=[
                WINDOW_ID_COL,
                WINDOW_COL,
                WINDOW_START_SECONDS_COL,
                "network_label",
                "host_label",
                "power_label",
                "final_multiclass_label",
            ]
        )
    labels = frames[0]
    for frame in frames[1:]:
        labels = labels.merge(
            frame.drop(columns=[WINDOW_COL, WINDOW_START_SECONDS_COL], errors="ignore"),
            on=WINDOW_ID_COL,
            how="outer",
        )
    labels[WINDOW_START_SECONDS_COL] = labels[WINDOW_ID_COL].astype("float64") * float(
        window_seconds
    )
    labels[WINDOW_COL] = labels[WINDOW_START_SECONDS_COL]
    for column in ("network_label", "host_label", "power_label"):
        if column not in labels.columns:
            labels[column] = "Benign"
        labels[column] = labels[column].fillna("Benign")
    labels["final_multiclass_label"] = labels[["network_label", "host_label", "power_label"]].apply(
        lambda row: highest_priority_attack_class(row.tolist()), axis=1
    )
    for class_name, flag in [
        ("Benign", "benign"),
        ("DoS", "dos_present"),
        ("Reconnaissance", "recon_present"),
        ("Backdoor", "backdoor_present"),
        ("Cryptojacking", "cryptojacking_present"),
    ]:
        labels[flag] = labels["final_multiclass_label"].eq(class_name)
    labels["any_attack_present"] = ~labels["final_multiclass_label"].eq("Benign")
    return labels.sort_values(WINDOW_ID_COL).reset_index(drop=True)


def _attach_multimodal_labels_to_graph(data, labels: pd.DataFrame, window_seconds: float) -> None:
    if labels.empty or not hasattr(data["evse"], "time"):
        return
    lookup = labels.set_index(WINDOW_ID_COL).to_dict(orient="index")
    if hasattr(data["evse"], "window_id"):
        evse_window_ids = data["evse"].window_id.detach().cpu().numpy().astype(np.int64)
        times = evse_window_ids.astype(float) * float(window_seconds)
    else:
        times = data["evse"].time.detach().cpu().numpy().astype(float)
        evse_window_ids = np.floor(times / float(window_seconds)).astype(np.int64)
    final_names = []
    network_names = []
    host_names = []
    power_names = []
    flags = {
        name: []
        for name in [
            "benign",
            "any_attack_present",
            "dos_present",
            "recon_present",
            "backdoor_present",
            "cryptojacking_present",
        ]
    }
    for window_id in evse_window_ids:
        row = lookup.get(int(window_id), {})
        final_names.append(str(row.get("final_multiclass_label", "Benign")))
        network_names.append(str(row.get("network_label", "Benign")))
        host_names.append(str(row.get("host_label", "Benign")))
        power_names.append(str(row.get("power_label", "Benign")))
        for flag in flags:
            flags[flag].append(bool(row.get(flag, False)))
    final_ids = torch.tensor(
        [CANONICAL_CLASS_TO_ID.get(name, 0) for name in final_names], dtype=torch.long
    )
    data["evse"].window_id = torch.tensor(evse_window_ids, dtype=torch.long)
    data["evse"].window_start_seconds = torch.tensor(
        evse_window_ids.astype(float) * float(window_seconds), dtype=torch.float32
    )
    data["evse"].final_multiclass_label = final_ids
    data["evse"].network_label = torch.tensor(
        [CANONICAL_CLASS_TO_ID.get(name, 0) for name in network_names], dtype=torch.long
    )
    data["evse"].host_label = torch.tensor(
        [CANONICAL_CLASS_TO_ID.get(name, 0) for name in host_names], dtype=torch.long
    )
    data["evse"].power_label = torch.tensor(
        [CANONICAL_CLASS_TO_ID.get(name, 0) for name in power_names], dtype=torch.long
    )
    for flag, values in flags.items():
        setattr(data["evse"], flag, torch.tensor(values, dtype=torch.bool))
    data["evse"].y = final_ids
    data.snapshot_labels = final_names
    data.parser_metadata["multimodal_label_counts"] = {
        name: int(final_names.count(name)) for name in CANONICAL_CLASS_NAMES
    }
    data.parser_metadata["network_label_counts"] = {
        name: int(network_names.count(name)) for name in CANONICAL_CLASS_NAMES
    }
    data.parser_metadata["host_label_counts"] = {
        name: int(host_names.count(name)) for name in CANONICAL_CLASS_NAMES
    }
    data.parser_metadata["power_label_counts"] = {
        name: int(power_names.count(name)) for name in CANONICAL_CLASS_NAMES
    }
    data.parser_metadata["snapshot_labels"] = final_names
    data.parser_metadata["active_class_list"] = CANONICAL_CLASS_NAMES
    data.parser_metadata["canonical_class_mapping"] = CANONICAL_CLASS_TO_ID
    data.parser_metadata["labels_forward_filled"] = False


def _edge_count(data, edge_type: tuple[str, str, str]) -> int:
    return (
        int(data[edge_type].edge_index.size(1))
        if edge_type in data.edge_types and hasattr(data[edge_type], "edge_index")
        else 0
    )


def _graph_sparsity_metrics(data, graph_source_type: str) -> dict[str, object]:
    snapshot_count = int(data["evse"].time.unique().numel())
    network_present = getattr(
        data["evse"], "network_present_mask", torch.zeros(snapshot_count, dtype=torch.bool)
    )
    network_present_count = int(data["evse"].time[network_present].unique().numel())
    comm_edges = _edge_count(data, EDGE_TYPE)
    rev_edges = _edge_count(data, (EDGE_TYPE[2], f"rev_{EDGE_TYPE[1]}", EDGE_TYPE[0]))
    next_edges = _edge_count(data, TEMPORAL_NEXT_EDGE_TYPE)
    prev_edges = _edge_count(data, TEMPORAL_PREV_EDGE_TYPE)
    total_edges = int(sum(_edge_count(data, edge_type) for edge_type in data.edge_types))
    denom = max(1, snapshot_count)
    network_present_fraction = float(network_present_count / denom)
    zero_fraction = float(1.0 - network_present_fraction)
    communication_per_snapshot = float(comm_edges / denom)
    temporal_edges = next_edges + prev_edges
    warnings_out: list[str] = []
    if zero_fraction > 0.50:
        warnings_out.append("high_zero_network_edge_fraction")
    if communication_per_snapshot < 0.10:
        warnings_out.append("extremely_sparse_network_edges")
    if comm_edges == 0 and graph_source_type == "host_power_only":
        warnings_out.append("telemetry_only_graph")
    if graph_source_type == "network_scenario" and snapshot_count > 5 * max(
        1, network_present_count
    ):
        warnings_out.append("huge_telemetry_tail")
    return {
        "network_present_snapshot_count": network_present_count,
        "snapshot_count": snapshot_count,
        "network_present_fraction": network_present_fraction,
        "zero_network_edge_snapshot_fraction": zero_fraction,
        "communication_edges_per_snapshot": communication_per_snapshot,
        "temporal_edges_per_snapshot": float(temporal_edges / denom),
        "communication_edge_count": comm_edges,
        "reverse_communication_edge_count": rev_edges,
        "temporal_next_edge_count": next_edges,
        "temporal_prev_edge_count": prev_edges,
        "total_edge_count": total_edges,
        "known_warnings": warnings_out,
    }


def _graph_manifest_entry(
    data, output_path: Path, scenario: str, state: str, snapshot_count: int
) -> dict[str, object]:
    metadata = getattr(data, "parser_metadata", {}) if hasattr(data, "parser_metadata") else {}
    graph_source_type = str(metadata.get("graph_source_type", "network_scenario"))
    final_labels = getattr(
        data["evse"],
        "final_multiclass_label",
        getattr(data["evse"], "y", torch.empty(0, dtype=torch.long)),
    )
    _, sizes = torch.unique_consecutive(data["evse"].time, return_counts=True)
    final_counts = Counter(final_labels[sizes.cumsum(0) - 1].tolist())
    named_counts = {
        CANONICAL_CLASS_NAMES[idx]: int(final_counts.get(idx, 0))
        for idx in range(len(CANONICAL_CLASS_NAMES))
    }
    sparsity = _graph_sparsity_metrics(data, graph_source_type)
    entry = {
        "graph_filename": output_path.name,
        "graph_path": str(output_path),
        "scenario_name": scenario,
        "state": state,
        "window_seconds": float(metadata.get("window_seconds", 5.0)),
        "window_tag": str(metadata.get("window_tag", "5s")),
        "graph_source_type": graph_source_type,
        "has_network_edges": bool(sparsity["communication_edge_count"] > 0),
        "has_host_features": bool(metadata.get("has_host_features", False)),
        "has_power_features": bool(metadata.get("has_power_features", False)),
        "label_source": metadata.get("label_source", "network_host_power_fusion"),
        "snapshot_count": int(snapshot_count),
        "class_counts_by_graph": named_counts,
        "node_feature_dimensions": {
            node_type: int(data[node_type].x.size(1))
            for node_type in data.node_types
            if hasattr(data[node_type], "x")
        },
        "edge_attr_dimensions": {
            str(edge_type): int(data[edge_type].edge_attr.size(1))
            for edge_type in data.edge_types
            if hasattr(data[edge_type], "edge_attr")
        },
        "edge_type_summary": {
            str(edge_type): _edge_count(data, edge_type) for edge_type in data.edge_types
        },
        "time_alignment": metadata.get("time_alignment_diagnostics", {}),
    }
    entry.update(sparsity)
    return entry


def write_parser_label_audit(out_dir: Path, audit_rows: list[dict[str, object]]) -> None:
    audit_df = pd.DataFrame(audit_rows)
    csv_path = out_dir / "parser_label_audit.csv"
    json_path = out_dir / "parser_label_audit.json"
    md_path = out_dir / "parser_label_audit.md"
    audit_df.to_csv(csv_path, index=False)
    payload = {"rows": audit_df.to_dict(orient="records")}
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    lines = ["# Parser Label Audit", ""]
    if not audit_df.empty:
        pivot = audit_df.pivot_table(
            index=["stage", "source"], columns="class", values="count", aggfunc="sum", fill_value=0
        )
        lines.append(pivot.to_markdown())
        lines.append("")
        dos = audit_df[audit_df["class"].eq("DoS")].groupby("stage")["count"].sum().to_dict()
        lines.append("## DoS Tracking")
        for stage, count in dos.items():
            lines.append(f"- {stage}: {int(count)}")
        if not dos:
            lines.append(
                "- No DoS rows were counted; inspect canonical label mappings and source files."
            )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved parser label audit: {csv_path}")
    print(f"Saved parser label audit: {json_path}")
    print(f"Saved parser label audit: {md_path}")


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", value.strip().lower()).strip("_")
    return cleaned or "unknown"


def comparable_value(value: object) -> str:
    return canonicalize_column(value)


def scenario_match_values(scenario: str) -> set[str]:
    """Return canonical scenario aliases used across network/host/power files."""

    canonical = comparable_value(scenario)
    aliases = {canonical}
    alias_map = {
        "vulnerability_scan": {"vuln_scan"},
        "service_detection_scan": {"service_detection", "serice_detection"},
        "syn_stealth_scan": {"syn_stealth"},
        "os_fingerprinting_scan": {"os_fingerprinting", "os_scan"},
    }
    aliases.update(alias_map.get(canonical, set()))
    return aliases


def extract_scenario_state(path: Path) -> tuple[str, str]:
    """Extract scenario/state from supported CICEVSE2024 network filenames.

    Supported examples:
      - udp-flood_charging.csv -> scenario=udp-flood, state=charging
      - EVSE-B-charging-udp-flood.csv -> scenario=udp-flood, state=charging
      - EVSE-B-MaliciousEV-aggressive-scan.csv -> scenario=aggressive-scan, state=MaliciousEV
    """

    stem = path.stem
    underscore_parts = stem.rsplit("_", 1)
    if len(underscore_parts) == 2 and all(underscore_parts):
        return underscore_parts[0], underscore_parts[1]

    dash_parts = stem.split("-")
    if len(dash_parts) >= 4 and dash_parts[0].lower() == "evse":
        state = dash_parts[2]
        scenario = "-".join(dash_parts[3:])
        if scenario and state:
            return scenario, state

    raise ValueError(
        f"Could not extract scenario/state from {path.name}. Expected a filename like "
        "'udp-flood_charging.csv' or 'EVSE-B-charging-udp-flood.csv'."
    )


def resolve_single_csv(path: str, role: str) -> Path:
    csv_path = Path(path).expanduser()
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {role} CSV: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise ValueError(f"Expected {role} to be a CSV file, got: {csv_path}")
    return csv_path


def load_combined_csv(
    path: Path,
    time_col: str,
    preferred_features: Sequence[str],
    use_all_numeric: bool = False,
    allow_unknown_labels: bool = False,
) -> pd.DataFrame:
    raw = _read_csv_with_diagnostics(path, context="combined telemetry CSV")
    raw = _drop_garbage_combined_rows(_repair_malformed_hpc_rows(raw))
    raw = _add_canonical_attack_column(raw, path.name, allow_unknown=allow_unknown_labels)
    counts = (
        Counter(
            _get_single_column(
                raw, "canonical_attack_class", context=f"{path.name} canonical label counts"
            ).tolist()
        )
        if "canonical_attack_class" in raw
        else Counter()
    )
    print(f"[INFO] Rows after cleaning for {path.name}: {len(raw)}")
    print(f"[INFO] Canonical label counts for {path.name}: {dict(counts)}")
    if use_all_numeric:
        return raw

    keep = {
        canonicalize_column(time_col),
        "state",
        "attack",
        "scenario",
        "attack_group",
        "label",
        "interface",
        "canonical_attack_class",
    }
    keep.update(canonicalize_column(col) for col in preferred_features)
    columns = [col for col in raw.columns if col in keep]
    return _deduplicate_columns(
        raw[columns].copy(), path.name, context="combined CSV selected columns"
    )


def infer_combined_feature_columns(
    df: pd.DataFrame,
    time_col: str,
    preferred: Sequence[str],
    use_all_numeric: bool = False,
) -> list[str]:
    """Infer a stable telemetry schema without accidentally selecting ids/timestamps."""

    exclude = {
        canonicalize_column(time_col),
        "state",
        "attack",
        "scenario",
        "attack_group",
        "label",
        "interface",
        ALIGNED_TIME_COL,
    }
    exclude.update(col for col in df.columns if col.startswith("unnamed"))
    if use_all_numeric:
        return numeric_like_columns(df, exclude=exclude)

    columns: list[str] = []
    for col in preferred:
        key = canonicalize_column(col)
        if key in df.columns and key not in exclude and key not in columns:
            columns.append(key)
    return columns or numeric_like_columns(df, exclude=exclude)[:32]


def filter_combined_by_scenario_state_with_status(
    df: pd.DataFrame,
    scenario: str,
    state: str,
    scenario_col: str,
    state_col: str,
    role: str,
) -> tuple[pd.DataFrame, str]:
    state_key = canonicalize_column(state_col)
    if state_key not in df.columns:
        raise ValueError(f"{role} combined CSV is missing required state column: {state_key}")

    scenario_keys = _candidate_scenario_columns(df, scenario_col)
    if not scenario_keys:
        raise ValueError(
            f"{role} combined CSV has no scenario/attack column. Tried "
            f"{[canonicalize_column(scenario_col), 'attack', 'scenario', 'attack_group', 'label']}."
        )

    state_values = _get_single_column(df, state_key, context=f"{role} scenario/state filter")
    state_mask = state_values.map(comparable_value) == comparable_value(state)
    scenario_values = scenario_match_values(scenario)

    for scenario_key in scenario_keys:
        scenario_values_series = _get_single_column(
            df, scenario_key, context=f"{role} scenario/state filter"
        )
        scenario_mask = scenario_values_series.map(comparable_value).isin(scenario_values)
        matched = df.loc[scenario_mask & state_mask].copy()
        if not matched.empty:
            return matched, "exact_scenario_match"

    operational_states = {"charging", "idle"}
    if comparable_value(state) not in operational_states:
        for scenario_key in scenario_keys:
            scenario_values_series = _get_single_column(
                df, scenario_key, context=f"{role} scenario-only filter"
            )
            scenario_mask = scenario_values_series.map(comparable_value).isin(scenario_values)
            matched = df.loc[scenario_mask].copy()
            if not matched.empty:
                status = "scenario_only_maliciousev_match"
                print(
                    f"Using scenario-only host/power match for MaliciousEV file: scenario={scenario!r}, state={state!r}, role={role}"
                )
                return matched, status

    return df.iloc[0:0].copy(), "no_match"


def filter_combined_by_scenario_state(
    df: pd.DataFrame,
    scenario: str,
    state: str,
    scenario_col: str,
    state_col: str,
    role: str,
) -> pd.DataFrame:
    matched, _ = filter_combined_by_scenario_state_with_status(
        df, scenario, state, scenario_col, state_col, role
    )
    return matched


def _candidate_scenario_columns(df: pd.DataFrame, requested: str) -> list[str]:
    preferred = [
        "attack",
        canonicalize_column(requested),
        "scenario",
        "attack_group",
        "label",
    ]
    seen: set[str] = set()
    cols: list[str] = []
    for col in preferred:
        if col in df.columns and col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def valid_seconds(df: pd.DataFrame, time_col: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype="float64")
    seconds = coerce_timestamp_seconds(
        _get_single_column(df, time_col, context="timestamp validation")
    )
    return seconds[seconds.notna() & np.isfinite(seconds)]


def align_to_scenario_baseline(
    network_df: pd.DataFrame,
    host_df: pd.DataFrame,
    power_df: pd.DataFrame,
    config: CICEVSEParserConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert each modality to scenario-local elapsed seconds.

    CICEVSE2024 network files use epoch milliseconds, while host/power logs may
    use relative seconds or datetime strings. For bucket aggregation we align
    each filtered modality to its own first timestamp, then merge by elapsed
    scenario time. This avoids enormous empty grids caused by mixed clocks.
    """

    net_time_col = infer_timestamp_column(
        network_df.columns, config.network_time_col, "network timestamp"
    )
    host_time_col = (
        infer_timestamp_column(host_df.columns, config.host_time_col, "host timestamp")
        if not host_df.empty
        else None
    )
    power_time_col = (
        infer_timestamp_column(power_df.columns, config.power_time_col, "power timestamp")
        if not power_df.empty
        else None
    )

    network_seconds = valid_seconds(network_df, net_time_col)
    if network_seconds.empty:
        raise ValueError("No valid network timestamps found for scenario alignment.")

    network_aligned = add_aligned_time(network_df, net_time_col, float(network_seconds.min()))
    if host_time_col:
        host_seconds = valid_seconds(host_df, host_time_col)
        host_aligned = (
            add_aligned_time(host_df, host_time_col, float(host_seconds.min()))
            if not host_seconds.empty
            else host_df.iloc[0:0].copy()
        )
    else:
        host_aligned = host_df.copy()
    if power_time_col:
        power_seconds = valid_seconds(power_df, power_time_col)
        power_aligned = (
            add_aligned_time(power_df, power_time_col, float(power_seconds.min()))
            if not power_seconds.empty
            else power_df.iloc[0:0].copy()
        )
    else:
        power_aligned = power_df.copy()
    return network_aligned, host_aligned, power_aligned


def add_aligned_time(df: pd.DataFrame, time_col: str, baseline: float) -> pd.DataFrame:
    seconds = coerce_timestamp_seconds(
        _get_single_column(df, time_col, context="scenario timestamp alignment")
    )
    valid = seconds.notna() & np.isfinite(seconds)
    out = df.loc[valid].copy()
    out[ALIGNED_TIME_COL] = seconds.loc[valid].astype("float64") - baseline
    return out


def drop_alignment_only_columns(df: pd.DataFrame, preserve: Sequence[str]) -> pd.DataFrame:
    """Drop raw clock/id columns after alignment so they cannot become features."""

    preserve_cols = {canonicalize_column(col) for col in preserve}
    drop_cols = [
        col for col in df.columns if col not in preserve_cols and _is_alignment_only_column(col)
    ]
    return df.drop(columns=drop_cols, errors="ignore")


def _is_alignment_only_column(col: str) -> bool:
    if col == ALIGNED_TIME_COL:
        return False
    return (
        col in {"time", "timestamp", "datetime", "date_time", "requested_timestamp"}
        or "first_seen" in col
        or "last_seen" in col
        or col.endswith("_time")
        or col.endswith("_timestamp")
        or "mac" in col
    )


def _drop_timestamp_edge_attr(data, edge_cols: Sequence[str]) -> None:
    if not edge_cols or TIMESTAMP_ATTR_NAME not in edge_cols:
        return

    keep_idx = [idx for idx, name in enumerate(edge_cols) if name != TIMESTAMP_ATTR_NAME]
    data[EDGE_TYPE].edge_attr = data[EDGE_TYPE].edge_attr[:, keep_idx]
    data.parser_metadata["edge_attr_columns"] = [edge_cols[idx] for idx in keep_idx]


def _add_filename_targets(
    network_df: pd.DataFrame,
    scenario: str,
    scenario_col: str,
    label_col: str,
) -> None:
    """Add scenario/label columns missing from separate per-scenario network CSVs."""

    scenario_key = canonicalize_column(scenario_col)
    label_key = canonicalize_column(label_col)
    if scenario_key not in network_df.columns:
        network_df[scenario_key] = scenario
    if label_key not in network_df.columns:
        network_df[label_key] = (
            0 if comparable_value(scenario) in {"none", "benign", "normal"} else 1
        )


# Only additive flow quantities have a meaningful sum over a time bucket.
FLOW_FEATURES = tuple(
    f"{direction}_{metric}"
    for direction in ("bidirectional", "src2dst", "dst2src")
    for metric in (
        "packets",
        "bytes",
        "duration_ms",
        "syn_packets",
        "ack_packets",
        "fin_packets",
        "rst_packets",
        "psh_packets",
        "urg_packets",
    )
)


def build_global_network_feature_schema(network_files: Sequence[Path]) -> NetworkFeatureSchema:
    """Check NFStream headers against a fixed, identifier-free feature list."""
    for path in network_files:
        header = canonicalize_columns(pd.read_csv(path, nrows=0))
        missing = set(FLOW_FEATURES).difference(header.columns)
        if missing:
            raise ValueError(f"{path.name} is missing flow columns: {sorted(missing)}")
    return NetworkFeatureSchema(list(FLOW_FEATURES), [], [])


def _aligned_duration_seconds(frame: pd.DataFrame) -> float:
    if frame.empty or ALIGNED_TIME_COL not in frame.columns:
        return 0.0
    values = pd.to_numeric(frame[ALIGNED_TIME_COL], errors="coerce")
    values = values[values.notna() & np.isfinite(values)]
    if values.empty:
        return 0.0
    return float(values.max() - values.min())


def _aligned_window_ids(frame: pd.DataFrame, window_seconds: float) -> set[int]:
    if frame.empty or ALIGNED_TIME_COL not in frame.columns:
        return set()
    ids = _window_id_from_seconds(
        _get_single_column(frame, ALIGNED_TIME_COL, context="time alignment diagnostics"),
        window_seconds,
    )
    ids = ids[ids.notna() & np.isfinite(ids)]
    return set(ids.astype("int64").tolist())


def _time_alignment_diagnostics(
    network_df: pd.DataFrame,
    host_df: pd.DataFrame,
    power_df: pd.DataFrame,
    data,
    window_seconds: float,
    graph_source_type: str,
) -> dict[str, object]:
    network_ids = _aligned_window_ids(network_df, window_seconds)
    host_ids = _aligned_window_ids(host_df, window_seconds)
    power_ids = _aligned_window_ids(power_df, window_seconds)
    modality_sets = [ids for ids in (network_ids, host_ids, power_ids) if ids]
    overlap = set.intersection(*modality_sets) if modality_sets else set()
    network_duration = _aligned_duration_seconds(network_df)
    host_duration = _aligned_duration_seconds(host_df)
    power_duration = _aligned_duration_seconds(power_df)
    evse_times = (
        data["evse"].time.detach().cpu().numpy().astype(float)
        if hasattr(data["evse"], "time")
        else np.asarray([])
    )
    selected_duration = float(evse_times.max() - evse_times.min()) if evse_times.size else 0.0
    host_ratio = float(host_duration / max(network_duration, 1e-9)) if network_duration > 0 else 0.0
    power_ratio = (
        float(power_duration / max(network_duration, 1e-9)) if network_duration > 0 else 0.0
    )
    warnings_out: list[str] = []
    if graph_source_type == "network_scenario":
        if host_ratio > MAX_ENV_DURATION_RATIO_TO_NETWORK_DEFAULT:
            warnings_out.append("host_duration_more_than_3x_network")
        if power_ratio > MAX_ENV_DURATION_RATIO_TO_NETWORK_DEFAULT:
            warnings_out.append("power_duration_more_than_3x_network")
        if network_ids and len(overlap) / max(1, len(network_ids)) < 0.50:
            warnings_out.append("low_modality_overlap")
        comm_edges = _edge_count(data, EDGE_TYPE)
        if int(data["evse"].num_nodes) > 1000 and comm_edges < 100:
            warnings_out.append("thousands_of_snapshots_fewer_than_100_communication_edges")
    return {
        "alignment_mode": "scenario_local_elapsed",
        "network_duration_seconds": network_duration,
        "host_duration_seconds": host_duration,
        "power_duration_seconds": power_duration,
        "selected_graph_duration_seconds": selected_duration,
        "network_window_count": len(network_ids),
        "host_window_count": len(host_ids),
        "power_window_count": len(power_ids),
        "overlap_window_count": len(overlap),
        "modality_duration_ratio_host_to_network": host_ratio,
        "modality_duration_ratio_power_to_network": power_ratio,
        "warnings": warnings_out,
    }


def _trim_env_to_network_horizon(
    network_df: pd.DataFrame,
    host_df: pd.DataFrame,
    power_df: pd.DataFrame,
    margin_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if network_df.empty or ALIGNED_TIME_COL not in network_df.columns:
        return host_df, power_df
    network_time = pd.to_numeric(network_df[ALIGNED_TIME_COL], errors="coerce")
    network_time = network_time[network_time.notna() & np.isfinite(network_time)]
    if network_time.empty:
        return host_df, power_df
    lo = float(network_time.min()) - float(margin_seconds)
    hi = float(network_time.max()) + float(margin_seconds)

    def trim(frame: pd.DataFrame, role: str) -> pd.DataFrame:
        if frame.empty or ALIGNED_TIME_COL not in frame.columns:
            return frame
        values = pd.to_numeric(frame[ALIGNED_TIME_COL], errors="coerce")
        kept = frame.loc[values.between(lo, hi, inclusive="both")].copy()
        dropped = len(frame) - len(kept)
        if dropped:
            print(
                f"[INFO] Trimmed {dropped} {role} rows outside network horizon + {margin_seconds}s margin."
            )
        if kept.empty and not frame.empty:
            print(f"[WARN] No {role} rows remain after trimming to network horizon.")
        return kept

    return trim(host_df, "host"), trim(power_df, "power")


def _add_temporal_evse_edges(data) -> None:
    num_nodes = int(data["evse"].num_nodes)
    if num_nodes <= 1 or not hasattr(data["evse"], "time"):
        data[TEMPORAL_NEXT_EDGE_TYPE].edge_index = torch.empty((2, 0), dtype=torch.long)
        data[TEMPORAL_NEXT_EDGE_TYPE].edge_attr = torch.empty((0, 4), dtype=torch.float32)
        data[TEMPORAL_PREV_EDGE_TYPE].edge_index = torch.empty((2, 0), dtype=torch.long)
        data[TEMPORAL_PREV_EDGE_TYPE].edge_attr = torch.empty((0, 4), dtype=torch.float32)
        return
    times = data["evse"].time.detach().cpu()
    dst_ids = (
        getattr(data["evse"], "dst_ip_id", torch.zeros(num_nodes, dtype=torch.long)).detach().cpu()
    )
    network_present = (
        getattr(data["evse"], "network_present_mask", torch.zeros(num_nodes, dtype=torch.bool))
        .detach()
        .cpu()
    )
    next_edges: list[tuple[int, int]] = []
    attrs: list[list[float]] = []
    for dst_id in sorted(set(int(v) for v in dst_ids.tolist())):
        idxs = [idx for idx, value in enumerate(dst_ids.tolist()) if int(value) == dst_id]
        idxs = sorted(idxs, key=lambda idx: float(times[idx]))
        for src, dst in zip(idxs[:-1], idxs[1:], strict=True):
            delta = float(times[dst] - times[src])
            next_edges.append((src, dst))
            attrs.append(
                [delta, 1.0, float(bool(network_present[src])), float(bool(network_present[dst]))]
            )
    if next_edges:
        edge_index = torch.tensor(next_edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(attrs, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 4), dtype=torch.float32)
    data[TEMPORAL_NEXT_EDGE_TYPE].edge_index = edge_index
    data[TEMPORAL_NEXT_EDGE_TYPE].edge_attr = edge_attr
    data[TEMPORAL_PREV_EDGE_TYPE].edge_index = edge_index.flip(0).clone()
    data[TEMPORAL_PREV_EDGE_TYPE].edge_attr = edge_attr.clone()
    if hasattr(data, "parser_metadata"):
        data.parser_metadata["temporal_edge_attr_columns"] = [
            "delta_t_seconds",
            "same_dst_ip_id",
            "network_present_source",
            "network_present_target",
        ]


def _ensure_communication_schema(
    data, network_schema: NetworkFeatureSchema, sentinel_ev_node: bool = False
) -> None:
    expected_cols = network_schema.edge_attr_columns_after_export
    if EDGE_TYPE not in data.edge_types:
        data[EDGE_TYPE].edge_index = torch.empty((2, 0), dtype=torch.long)
    num_edges = int(data[EDGE_TYPE].edge_index.size(1))
    if num_edges:
        cols = data.parser_metadata["edge_attr_columns"]
        if cols != network_schema.edge_attr_columns_before_timestamp_drop:
            raise ValueError("Unexpected feature order before dropping the timestamp")
        _drop_timestamp_edge_attr(data, cols)
        if data[EDGE_TYPE].edge_attr.shape != (num_edges, len(expected_cols)):
            raise ValueError("Communication attributes do not match the declared schema")
        if not torch.count_nonzero(data[EDGE_TYPE].edge_attr):
            raise ValueError("All communication features are zero despite observed flows")
    else:
        data[EDGE_TYPE].edge_attr = torch.empty((0, len(expected_cols)), dtype=torch.float32)
    if "ev" not in data.node_types or not hasattr(data["ev"], "x") or sentinel_ev_node:
        data["ev"].x = torch.zeros((1 if sentinel_ev_node else 0, 1), dtype=torch.float32)
    data.parser_metadata["edge_attr_columns"] = list(expected_cols)
    data.parser_metadata["network_numeric_feature_columns"] = list(
        network_schema.numeric_feature_columns
    )
    data.parser_metadata["network_categorical_feature_columns"] = list(
        network_schema.onehot_feature_columns
    )
    data.parser_metadata["sentinel_ev_node"] = bool(sentinel_ev_node)


def _host_power_only_filter(df: pd.DataFrame, class_name: str, state: str) -> pd.DataFrame:
    if df.empty or "canonical_attack_class" not in df.columns or "state" not in df.columns:
        return df.iloc[0:0].copy()
    class_values = _get_single_column(
        df, "canonical_attack_class", context="host/power-only class filter"
    )
    state_values = _get_single_column(df, "state", context="host/power-only state filter")
    mask = class_values.eq(class_name) & state_values.map(comparable_value).eq(
        comparable_value(state)
    )
    return df.loc[mask].copy()


def _align_host_power_only(
    host_df: pd.DataFrame,
    power_df: pd.DataFrame,
    config: CICEVSEParserConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align host/power-only modalities to local elapsed time without creating huge cross-clock gaps."""

    host_time_col = (
        infer_timestamp_column(host_df.columns, config.host_time_col, "host timestamp")
        if not host_df.empty
        else None
    )
    power_time_col = (
        infer_timestamp_column(power_df.columns, config.power_time_col, "power timestamp")
        if not power_df.empty
        else None
    )

    if host_time_col:
        host_seconds = valid_seconds(host_df, host_time_col)
        host_aligned = (
            add_aligned_time(host_df, host_time_col, float(host_seconds.min()))
            if not host_seconds.empty
            else host_df.iloc[0:0].copy()
        )
    else:
        host_aligned = host_df.copy()

    if power_time_col:
        power_seconds = valid_seconds(power_df, power_time_col)
        power_aligned = (
            add_aligned_time(power_df, power_time_col, float(power_seconds.min()))
            if not power_seconds.empty
            else power_df.iloc[0:0].copy()
        )
    else:
        power_aligned = power_df.copy()

    return host_aligned, power_aligned


def _host_power_only_time_debug_row(
    class_name: str,
    state: str,
    modality: str,
    raw_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    time_col: str | None,
    window_seconds: float,
) -> dict[str, object]:
    raw_seconds = (
        valid_seconds(raw_df, time_col)
        if time_col and not raw_df.empty
        else pd.Series(dtype="float64")
    )
    aligned_seconds = (
        pd.to_numeric(aligned_df[ALIGNED_TIME_COL], errors="coerce")
        if ALIGNED_TIME_COL in aligned_df.columns
        else pd.Series(dtype="float64")
    )
    aligned_seconds = aligned_seconds[aligned_seconds.notna() & np.isfinite(aligned_seconds)]
    window_ids = (
        _window_id_from_seconds(aligned_seconds, window_seconds)
        if not aligned_seconds.empty
        else pd.Series(dtype="float64")
    )
    window_ids = window_ids[window_ids.notna() & np.isfinite(window_ids)]
    complete_count = 0
    if not window_ids.empty:
        complete_count = int(window_ids.max() - window_ids.min()) + 1
    return {
        "class_name": class_name,
        "state": state,
        "modality": modality,
        "row_count": int(len(raw_df)),
        "raw_time_min": float(raw_seconds.min()) if not raw_seconds.empty else None,
        "raw_time_max": float(raw_seconds.max()) if not raw_seconds.empty else None,
        "raw_duration_seconds": float(raw_seconds.max() - raw_seconds.min())
        if not raw_seconds.empty
        else 0.0,
        "aligned_time_min": float(aligned_seconds.min()) if not aligned_seconds.empty else None,
        "aligned_time_max": float(aligned_seconds.max()) if not aligned_seconds.empty else None,
        "aligned_duration_seconds": float(aligned_seconds.max() - aligned_seconds.min())
        if not aligned_seconds.empty
        else 0.0,
        "min_window_id": int(window_ids.min()) if not window_ids.empty else None,
        "max_window_id": int(window_ids.max()) if not window_ids.empty else None,
        "observed_window_count": int(window_ids.nunique()) if not window_ids.empty else 0,
        "complete_grid_window_count": complete_count,
        "selected_grid_mode": "observed_only",
    }


def _append_host_power_only_time_debug(
    out_dir: Path,
    rows: list[dict[str, object]],
) -> None:
    path = out_dir / "host_power_only_time_debug.csv"
    new_df = pd.DataFrame(rows)
    if path.exists():
        old_df = pd.read_csv(path)
        new_df = pd.concat([old_df, new_df], ignore_index=True, sort=False)
        new_df = new_df.drop_duplicates(subset=["class_name", "state", "modality"], keep="last")
    new_df.to_csv(path, index=False)
    print(f"  host/power-only time debug: {path}")


def _validate_host_power_only_time_debug(rows: list[dict[str, object]]) -> None:
    for row in rows:
        if int(row.get("observed_window_count") or 0) == 0:
            raise ValueError(
                f"Host/power-only {row['class_name']}/{row['state']} has zero observed {row['modality']} windows."
            )
        if str(row.get("selected_grid_mode")) != "observed_only":
            raise ValueError(f"Host/power-only graph attempted non-observed grid mode: {row}")
        if int(row.get("complete_grid_window_count") or 0) > 100_000:
            raise ValueError(f"Host/power-only complete grid would exceed safety cap: {row}")
        if float(row.get("aligned_duration_seconds") or 0.0) > 7 * 24 * 3600:
            raise ValueError(f"Host/power-only aligned duration exceeds 7 days: {row}")


def _write_dataframe_report(rows: list[dict[str, object]], csv_path: Path, json_path: Path) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps({"rows": df.to_dict(orient="records")}, indent=2, default=str), encoding="utf-8"
    )
    print(f"  saved report: {csv_path}")
    print(f"  saved report: {json_path}")


def _save_bar_plot(
    rows: list[dict[str, object]], x_col: str, y_col: str, title: str, output_path: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"[WARN] Could not create plot {output_path.name}: {exc}")
        return
    if not rows:
        return
    df = pd.DataFrame(rows)
    if x_col not in df.columns or y_col not in df.columns:
        return
    fig_width = max(8, min(24, 0.35 * len(df)))
    fig, ax = plt.subplots(figsize=(fig_width, 5))
    ax.bar(df[x_col].astype(str), pd.to_numeric(df[y_col], errors="coerce").fillna(0.0))
    ax.set_title(title)
    ax.set_ylabel(y_col)
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"  saved plot: {output_path}")


def write_parser_diagnostic_reports(
    out_dir: Path, graph_manifest_entries: list[dict[str, object]]
) -> None:
    sparsity_rows = []
    time_rows = []
    for entry in graph_manifest_entries:
        sparsity_rows.append(
            {
                "graph_filename": entry.get("graph_filename"),
                "graph_source_type": entry.get("graph_source_type"),
                "snapshot_count": entry.get("snapshot_count"),
                "network_present_snapshot_count": entry.get("network_present_snapshot_count"),
                "network_present_fraction": entry.get("network_present_fraction"),
                "zero_network_edge_snapshot_fraction": entry.get(
                    "zero_network_edge_snapshot_fraction"
                ),
                "communication_edges_per_snapshot": entry.get("communication_edges_per_snapshot"),
                "temporal_edges_per_snapshot": entry.get("temporal_edges_per_snapshot"),
                "communication_edge_count": entry.get("communication_edge_count"),
                "reverse_communication_edge_count": entry.get("reverse_communication_edge_count"),
                "temporal_next_edge_count": entry.get("temporal_next_edge_count"),
                "temporal_prev_edge_count": entry.get("temporal_prev_edge_count"),
                "total_edge_count": entry.get("total_edge_count"),
                "known_warnings": ";".join(entry.get("known_warnings", [])),
            }
        )
        time_payload = dict(entry.get("time_alignment", {}) or {})
        time_payload.update(
            {
                "graph_filename": entry.get("graph_filename"),
                "graph_source_type": entry.get("graph_source_type"),
            }
        )
        time_rows.append(time_payload)
    _write_dataframe_report(
        sparsity_rows,
        out_dir / "graph_sparsity_report_5s.csv",
        out_dir / "graph_sparsity_report_5s.json",
    )
    _write_dataframe_report(
        time_rows,
        out_dir / "time_alignment_report_5s.csv",
        out_dir / "time_alignment_report_5s.json",
    )
    _save_bar_plot(
        sparsity_rows,
        "graph_filename",
        "total_edge_count",
        "Edge count distribution (5s)",
        out_dir / "edge_count_distribution_5s.png",
    )
    _save_bar_plot(
        sparsity_rows,
        "graph_filename",
        "zero_network_edge_snapshot_fraction",
        "Zero network-edge snapshot fraction by graph (5s)",
        out_dir / "zero_network_edge_fraction_by_graph_5s.png",
    )
    _save_bar_plot(
        sparsity_rows,
        "graph_filename",
        "communication_edges_per_snapshot",
        "Communication edges per snapshot by graph (5s)",
        out_dir / "communication_edges_per_snapshot_by_graph_5s.png",
    )


def write_final_parser_validation_report(
    out_dir: Path,
    graph_manifest_entries: list[dict[str, object]],
    validation: ExportValidationState,
) -> None:
    snapshot_counts = Counter()
    for entry in graph_manifest_entries:
        snapshot_counts.update(
            {k: int(v) for k, v in (entry.get("class_counts_by_graph", {}) or {}).items()}
        )
    pass_conditions = {
        "expected_37_graphs": len(graph_manifest_entries) == 37,
        "all_five_classes_nonzero": all(
            snapshot_counts.get(name, 0) > 0 for name in CANONICAL_CLASS_NAMES
        ),
        "feature_dimensions_consistent": bool(
            validation.node_feature_dims and validation.edge_feature_dims
        ),
        "temporal_edges_exist_when_possible": all(
            int(entry.get("snapshot_count", 0)) <= 1
            or int(entry.get("temporal_next_edge_count", 0)) > 0
            for entry in graph_manifest_entries
        ),
        "network_present_fraction_reported": all(
            "network_present_fraction" in entry for entry in graph_manifest_entries
        ),
        "time_alignment_report_exists": (out_dir / "time_alignment_report_5s.csv").exists(),
    }
    payload = {
        "selected_graph_file_count": len(graph_manifest_entries),
        "graph_snapshot_label_counts": {
            name: int(snapshot_counts.get(name, 0)) for name in CANONICAL_CLASS_NAMES
        },
        "node_feature_dimensions": validation.node_feature_dims,
        "edge_feature_dimensions": {
            str(key): value for key, value in validation.edge_feature_dims.items()
        },
        "pass_conditions": pass_conditions,
        "graph_filenames": [entry.get("graph_filename") for entry in graph_manifest_entries],
    }
    (out_dir / "final_parser_validation_report_5s.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    lines = ["# Final Parser Validation Report (5s)", ""]
    for key, value in pass_conditions.items():
        lines.append(f"- {key}: {'PASS' if value else 'FAIL'}")
    lines.append("")
    lines.append("## Graph Snapshot Label Counts")
    for name in CANONICAL_CLASS_NAMES:
        lines.append(f"- {name}: {int(snapshot_counts.get(name, 0))}")
    (out_dir / "final_parser_validation_report_5s.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"  final parser validation report: {out_dir / 'final_parser_validation_report_5s.md'}")
    print(f"  final parser validation report: {out_dir / 'final_parser_validation_report_5s.json'}")
    if not all(pass_conditions.values()):
        print(
            "[WARN] One or more final parser validation checks failed; inspect final_parser_validation_report_5s.json before notebook training."
        )


def validate_graph_against_global_schema(
    data,
    network_schema: NetworkFeatureSchema,
    validation: ExportValidationState,
    output_path: Path,
) -> None:
    metadata = getattr(data, "parser_metadata", {})
    scenario = metadata.get("scenario", "unknown") if isinstance(metadata, dict) else "unknown"
    state = metadata.get("state", "unknown") if isinstance(metadata, dict) else "unknown"
    context = f"{output_path.name} (scenario={scenario!r}, state={state!r})"

    node_types = list(data.node_types)
    if validation.expected_node_types is None:
        validation.expected_node_types = node_types
    elif node_types != validation.expected_node_types:
        raise ValueError(
            f"{context} node types {node_types} do not match previous graphs {validation.expected_node_types}."
        )

    edge_types = list(data.edge_types)
    if validation.expected_edge_types is None:
        validation.expected_edge_types = edge_types
    elif edge_types != validation.expected_edge_types:
        raise ValueError(
            f"{context} edge types {edge_types} do not match previous graphs {validation.expected_edge_types}."
        )

    destination_node_types = {edge_type[2] for edge_type in edge_types}
    missing_destinations = sorted(set(node_types) - destination_node_types)
    if missing_destinations:
        raise ValueError(
            f"{context} node types are never destinations in any relation: {missing_destinations}."
        )

    edge_cols = list(metadata.get("edge_attr_columns", [])) if isinstance(metadata, dict) else []
    expected_edge_cols = network_schema.edge_attr_columns_after_export
    if edge_cols != expected_edge_cols:
        raise ValueError(
            f"{context} has invalid edge feature ordering/dimension. "
            f"Expected {len(expected_edge_cols)} columns, found {len(edge_cols)}. "
            f"First mismatch: {next(((i, a, b) for i, (a, b) in enumerate(zip(expected_edge_cols, edge_cols, strict=False)) if a != b), None)}"
        )

    evse_cols = list(metadata.get("evse_feature_columns", [])) if isinstance(metadata, dict) else []
    if validation.expected_evse_feature_columns is None:
        validation.expected_evse_feature_columns = evse_cols
    elif evse_cols != validation.expected_evse_feature_columns:
        raise ValueError(f"{context} EVSE feature columns do not match previous graphs.")

    for node_type in node_types:
        store = data[node_type]
        if not hasattr(store, "x"):
            raise ValueError(f"{context} node type {node_type!r} is missing x features.")
        if store.x.dim() != 2:
            raise ValueError(
                f"{context} node type {node_type!r} x must be 2D, got shape {tuple(store.x.shape)}."
            )
        if not torch.isfinite(store.x).all():
            raise ValueError(
                f"{context} node type {node_type!r} contains non-finite feature values."
            )
        dim = int(store.x.size(1))
        previous = validation.node_feature_dims.get(node_type)
        if previous is None:
            validation.node_feature_dims[node_type] = dim
        elif previous != dim:
            raise ValueError(
                f"{context} node type {node_type!r} has feature dimension {dim}; expected {previous}."
            )
        if hasattr(store, "y"):
            if store.y.numel() != store.x.size(0):
                raise ValueError(
                    f"{context} node type {node_type!r} y length {store.y.numel()} does not match nodes {store.x.size(0)}."
                )
            if store.y.dtype not in {
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
                torch.bool,
            }:
                raise ValueError(
                    f"{context} node type {node_type!r} y must be integer/bool labels, got {store.y.dtype}."
                )

    for edge_type in edge_types:
        store = data[edge_type]
        if not hasattr(store, "edge_index"):
            raise ValueError(f"{context} edge type {edge_type} is missing edge_index.")
        if store.edge_index.dim() != 2 or store.edge_index.size(0) != 2:
            raise ValueError(
                f"{context} edge type {edge_type} edge_index must have shape [2, E], got {tuple(store.edge_index.shape)}."
            )
        num_edges = int(store.edge_index.size(1))
        src_type, _, dst_type = edge_type
        if num_edges:
            if int(store.edge_index.min()) < 0:
                raise ValueError(f"{context} edge type {edge_type} has negative node indices.")
            if int(store.edge_index[0].max()) >= data[src_type].x.size(0) or int(
                store.edge_index[1].max()
            ) >= data[dst_type].x.size(0):
                raise ValueError(f"{context} edge type {edge_type} has out-of-bounds node indices.")
        if hasattr(store, "edge_attr"):
            if store.edge_attr.dim() != 2:
                raise ValueError(
                    f"{context} edge type {edge_type} edge_attr must be 2D, got {tuple(store.edge_attr.shape)}."
                )
            if store.edge_attr.size(0) != num_edges:
                raise ValueError(
                    f"{context} edge type {edge_type} edge_attr rows {store.edge_attr.size(0)} do not match edges {num_edges}."
                )
            if not torch.isfinite(store.edge_attr).all():
                raise ValueError(
                    f"{context} edge type {edge_type} contains non-finite edge_attr values."
                )
            edge_dim = int(store.edge_attr.size(1))
            previous = validation.edge_feature_dims.get(edge_type)
            if previous is None:
                validation.edge_feature_dims[edge_type] = edge_dim
            elif previous != edge_dim:
                raise ValueError(
                    f"{context} edge type {edge_type} has edge_attr dimension {edge_dim}; expected {previous}."
                )
            if edge_type == EDGE_TYPE and edge_dim != len(expected_edge_cols):
                raise ValueError(
                    f"{context} forward edge_attr tensor has dimension {edge_dim}; expected {len(expected_edge_cols)}."
                )
            validation.edge_dims_found.add(edge_dim)
        if hasattr(store, "y"):
            if store.y.numel() != num_edges:
                raise ValueError(
                    f"{context} edge type {edge_type} y length {store.y.numel()} does not match edges {num_edges}."
                )
            if store.y.dtype not in {
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
                torch.bool,
            }:
                raise ValueError(
                    f"{context} edge type {edge_type} y must be integer/bool labels, got {store.y.dtype}."
                )

    expected_reverse = (EDGE_TYPE[2], f"rev_{EDGE_TYPE[1]}", EDGE_TYPE[0])
    if EDGE_TYPE in edge_types:
        if expected_reverse not in edge_types:
            raise ValueError(
                f"{context} is missing reverse communication edge type {expected_reverse}."
            )
        if not torch.equal(data[expected_reverse].edge_index, data[EDGE_TYPE].edge_index.flip(0)):
            raise ValueError(
                f"{context} reverse edge connectivity for {expected_reverse} does not mirror {EDGE_TYPE}."
            )
    if TEMPORAL_NEXT_EDGE_TYPE in edge_types or TEMPORAL_PREV_EDGE_TYPE in edge_types:
        if TEMPORAL_NEXT_EDGE_TYPE not in edge_types or TEMPORAL_PREV_EDGE_TYPE not in edge_types:
            raise ValueError(f"{context} must include both temporal next and prev edge types.")
        if not torch.equal(
            data[TEMPORAL_PREV_EDGE_TYPE].edge_index,
            data[TEMPORAL_NEXT_EDGE_TYPE].edge_index.flip(0),
        ):
            raise ValueError(f"{context} temporal prev edges do not mirror temporal next edges.")

    validation.expected_edge_attr_columns = expected_edge_cols
    validation.graphs_exported += 1


def write_global_schema(
    out_dir: Path, network_schema: NetworkFeatureSchema, network_files: Sequence[Path]
) -> Path:
    schema_path = out_dir / "global_feature_schema.json"
    payload = network_schema.to_json_dict()
    payload["source_network_files"] = [path.name for path in network_files]
    payload["num_source_network_files"] = len(network_files)
    schema_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return schema_path


def parser_saved_graph_diagnostics(
    data, scenario: str, state: str, output_path: Path
) -> dict[str, object]:
    evse_x = data["evse"].x.detach().cpu() if hasattr(data["evse"], "x") else torch.empty((0, 0))
    edge_store = data[EDGE_TYPE]
    edge_y = edge_store.y.detach().cpu().tolist() if hasattr(edge_store, "y") else []
    node_y = data["evse"].y.detach().cpu().tolist() if hasattr(data["evse"], "y") else []
    before = dict(getattr(data, "parser_metadata", {}).get("evse_feature_diagnostics", {}))
    after_nonzero = float((evse_x != 0).float().mean().item()) if evse_x.numel() else 0.0
    after_all_zero_cols = []
    after_constant_cols = []
    if evse_x.ndim == 2 and evse_x.shape[1] > 0:
        after_all_zero_cols = [
            int(idx) for idx in torch.where((evse_x == 0).all(dim=0))[0].tolist()
        ]
        after_constant_cols = [
            int(idx)
            for idx in torch.where(evse_x.float().std(dim=0, unbiased=False) == 0)[0].tolist()
        ]
    before.update(
        {
            "scenario_name": scenario,
            "state": state,
            "feature_nonzero_fraction_after_export_scaling": after_nonzero,
            "all_zero_columns_after_export_scaling": after_all_zero_cols,
            "constant_columns_after_export_scaling": after_constant_cols,
            "edge_label_counts": {str(k): int(v) for k, v in Counter(edge_y).items()},
            "node_label_counts": {str(k): int(v) for k, v in Counter(node_y).items()},
            "saved_node_shapes": {
                node_type: tuple(data[node_type].x.shape)
                for node_type in data.node_types
                if hasattr(data[node_type], "x")
            },
            "saved_edge_shapes": {
                str(edge_type): {
                    "edge_index": tuple(data[edge_type].edge_index.shape),
                    "edge_attr": tuple(data[edge_type].edge_attr.shape)
                    if hasattr(data[edge_type], "edge_attr")
                    else None,
                }
                for edge_type in data.edge_types
            },
            "output_path": str(output_path),
        }
    )
    if (
        float(before.get("unmatched_fraction", 0.0)) > 0.50
        and int(before.get("raw_host_rows", 0)) + int(before.get("raw_power_rows", 0)) > 0
    ):
        before["likely_parser_bug"] = (
            "high EVSE telemetry unmatched fraction; inspect timestamp alignment/join columns"
        )
    print("\nParser Save Diagnostics")
    for key in (
        "scenario_name",
        "state",
        "raw_network_rows",
        "raw_host_rows",
        "raw_power_rows",
        "matched_evse_rows_after_timestamp_join",
        "unmatched_fraction",
        "feature_nonzero_fraction_before_scaling",
        "feature_nonzero_fraction_after_scaling",
        "feature_nonzero_fraction_after_export_scaling",
        "all_zero_columns_before_scaling",
        "all_zero_columns_after_scaling",
        "all_zero_columns_after_export_scaling",
        "constant_columns_before_scaling",
        "constant_columns_after_export_scaling",
        "edge_label_counts",
        "node_label_counts",
        "saved_node_shapes",
        "saved_edge_shapes",
        "feature_source_status",
        "likely_parser_bug",
    ):
        if key in before:
            print(f"  {key}: {before[key]}")
    data.parser_metadata["evse_feature_diagnostics"] = before
    return before


def build_one_scenario_window(
    network_file: Path,
    host_filtered: pd.DataFrame,
    power_filtered: pd.DataFrame,
    args: argparse.Namespace,
    window_seconds: float,
    out_dir: Path,
) -> tuple[Path, int, dict[str, object]]:
    scenario, state = extract_scenario_state(network_file)
    network_df = _read_csv_with_diagnostics(
        network_file,
        context="network scenario CSV",
        usecols=lambda col: (
            canonicalize_column(col)
            in {*FLOW_FEATURES, "src_ip", "dst_ip", "bidirectional_first_seen_ms"}
        ),
    )
    _add_filename_targets(network_df, scenario, args.network_scenario_col, args.network_label_col)

    config = CICEVSEParserConfig(
        window_seconds=window_seconds,
        chunksize=args.chunksize,
        objective=args.objective,
        network_time_col=ALIGNED_TIME_COL,
        network_label_col=args.network_label_col,
        network_scenario_col=args.network_scenario_col,
        host_time_col=ALIGNED_TIME_COL,
        power_time_col=ALIGNED_TIME_COL,
        random_ev_features=args.random_ev_features,
        ev_feature_dim=args.ev_feature_dim,
        include_mapping_metadata=args.include_mapping_metadata,
        feature_scaling="none",
        max_host_power_carry_forward_seconds=MAX_HOST_POWER_CARRY_FORWARD_SECONDS_DEFAULT
        if args.max_host_power_carry_forward_seconds is None
        else args.max_host_power_carry_forward_seconds,
        max_complete_window_count=MAX_COMPLETE_WINDOW_COUNT,
        max_graph_snapshot_count=MAX_GRAPH_SNAPSHOT_COUNT,
        network_feature_columns=getattr(args, "network_feature_columns", None),
        network_categorical_columns=getattr(args, "network_categorical_columns", None),
        network_onehot_columns=getattr(args, "network_onehot_columns", None),
        host_feature_columns=getattr(args, "host_feature_columns", None),
        power_feature_columns=getattr(args, "power_feature_columns", None),
    )

    network_aligned, host_aligned, power_aligned = align_to_scenario_baseline(
        network_df=network_df,
        host_df=host_filtered,
        power_df=power_filtered,
        config=config,
    )
    if getattr(args, "trim_env_to_network_horizon", True):
        host_aligned, power_aligned = _trim_env_to_network_horizon(
            network_aligned,
            host_aligned,
            power_aligned,
            getattr(args, "env_context_margin_seconds", ENV_CONTEXT_MARGIN_SECONDS_DEFAULT),
        )
    multimodal_labels = _multimodal_window_labels(
        network_aligned, host_aligned, power_aligned, scenario, float(window_seconds)
    )

    network_aligned = drop_alignment_only_columns(
        network_aligned,
        preserve=[
            ALIGNED_TIME_COL,
            config.network_src_col,
            config.network_dst_col,
            args.network_label_col,
            args.network_scenario_col,
        ],
    )
    host_aligned = drop_alignment_only_columns(host_aligned, preserve=[ALIGNED_TIME_COL])
    power_aligned = drop_alignment_only_columns(power_aligned, preserve=[ALIGNED_TIME_COL])

    with tempfile.TemporaryDirectory(prefix="cicevse_scenario_") as tmp:
        tmp_dir = Path(tmp)
        network_tmp = tmp_dir / "network.csv"
        host_tmp = tmp_dir / "host.csv"
        power_tmp = tmp_dir / "power.csv"
        network_aligned.copy().to_csv(network_tmp, index=False)
        host_aligned.copy().to_csv(host_tmp, index=False)
        power_aligned.copy().to_csv(power_tmp, index=False)

        parser = CICEVSEHeteroGraphParser(config)
        data = parser.parse([str(network_tmp)], [str(host_tmp)], [str(power_tmp)])

    _attach_multimodal_labels_to_graph(data, multimodal_labels, float(window_seconds))
    sort_evse_nodes(data)
    _ensure_communication_schema(data, args.network_feature_schema, sentinel_ev_node=False)
    data.parser_metadata["final_feature_scaling"] = "deferred_to_training_split"
    add_reverse_edges(data)
    _add_temporal_evse_edges(data)
    snapshot_count = int(data["evse"].time.unique().numel())
    data.parser_metadata.update(
        {
            "scenario": scenario,
            "scenario_name": scenario,
            "state": state,
            "source_network_file": str(network_file),
            "window_seconds": window_seconds,
            "window_tag": window_tag(window_seconds),
            "active_class_list": CANONICAL_CLASS_NAMES,
            "canonical_class_mapping": CANONICAL_CLASS_TO_ID,
            "snapshot_count": snapshot_count,
            "boundary_control": "windowing performed independently for this source file; no cross-file temporal carryover",
            "graph_source_type": "network_scenario",
            "has_network_edges": bool(_edge_count(data, EDGE_TYPE) > 0),
            "has_host_features": not host_aligned.empty,
            "has_power_features": not power_aligned.empty,
            "label_source": "network_host_power_fusion",
            "feature_forward_fill_limit_seconds": config.max_host_power_carry_forward_seconds,
            "labels_forward_filled": False,
        }
    )
    data.parser_metadata["time_alignment_diagnostics"] = _time_alignment_diagnostics(
        network_aligned,
        host_aligned,
        power_aligned,
        data,
        float(window_seconds),
        "network_scenario",
    )

    output_name = f"{safe_name(scenario)}_{safe_name(state)}_{window_tag(window_seconds)}.pt"
    output_path = out_dir / output_name
    validate_graph_against_global_schema(
        data, args.network_feature_schema, args.export_validation, output_path
    )
    parser_saved_graph_diagnostics(data, scenario, state, output_path)
    manifest_entry = _graph_manifest_entry(data, output_path, scenario, state, snapshot_count)
    torch.save(data, output_path)
    return output_path, snapshot_count, manifest_entry


def build_host_power_only_window(
    class_name: str,
    state: str,
    host_combined: pd.DataFrame,
    power_combined: pd.DataFrame,
    args: argparse.Namespace,
    window_seconds: float,
    out_dir: Path,
) -> tuple[Path, int, dict[str, object]] | None:
    host_filtered = _host_power_only_filter(host_combined, class_name, state)
    power_filtered = _host_power_only_filter(power_combined, class_name, state)
    if host_filtered.empty and power_filtered.empty:
        print(
            f"[WARN] Skipping host/power-only graph for {class_name}/{state}: no host or power rows matched."
        )
        return None

    config = CICEVSEParserConfig(
        window_seconds=window_seconds,
        chunksize=args.chunksize,
        objective=args.objective,
        network_time_col=ALIGNED_TIME_COL,
        network_label_col=args.network_label_col,
        network_scenario_col=args.network_scenario_col,
        host_time_col=ALIGNED_TIME_COL,
        power_time_col=ALIGNED_TIME_COL,
        random_ev_features=args.random_ev_features,
        ev_feature_dim=args.ev_feature_dim,
        include_mapping_metadata=args.include_mapping_metadata,
        feature_scaling="none",
        max_host_power_carry_forward_seconds=MAX_HOST_POWER_CARRY_FORWARD_SECONDS_DEFAULT
        if args.max_host_power_carry_forward_seconds is None
        else args.max_host_power_carry_forward_seconds,
        max_complete_window_count=MAX_COMPLETE_WINDOW_COUNT,
        max_graph_snapshot_count=MAX_GRAPH_SNAPSHOT_COUNT,
        network_feature_columns=getattr(args, "network_feature_columns", None),
        network_categorical_columns=getattr(args, "network_categorical_columns", None),
        network_onehot_columns=getattr(args, "network_onehot_columns", None),
        host_feature_columns=getattr(args, "host_feature_columns", None),
        power_feature_columns=getattr(args, "power_feature_columns", None),
    )
    host_aligned, power_aligned = _align_host_power_only(host_filtered, power_filtered, config)
    host_time_col = (
        infer_timestamp_column(host_filtered.columns, args.host_time_col, "host timestamp")
        if not host_filtered.empty
        else None
    )
    power_time_col = (
        infer_timestamp_column(power_filtered.columns, args.power_time_col, "power timestamp")
        if not power_filtered.empty
        else None
    )
    debug_rows = []
    if not host_filtered.empty:
        debug_rows.append(
            _host_power_only_time_debug_row(
                class_name,
                state,
                "host",
                host_filtered,
                host_aligned,
                host_time_col,
                float(window_seconds),
            )
        )
    if not power_filtered.empty:
        debug_rows.append(
            _host_power_only_time_debug_row(
                class_name,
                state,
                "power",
                power_filtered,
                power_aligned,
                power_time_col,
                float(window_seconds),
            )
        )
    _validate_host_power_only_time_debug(debug_rows)
    _append_host_power_only_time_debug(out_dir, debug_rows)
    network_aligned = pd.DataFrame(columns=[ALIGNED_TIME_COL, "canonical_attack_class"])
    multimodal_labels = _multimodal_window_labels(
        network_aligned, host_aligned, power_aligned, class_name, float(window_seconds)
    )
    host_aligned = drop_alignment_only_columns(host_aligned, preserve=[ALIGNED_TIME_COL])
    power_aligned = drop_alignment_only_columns(power_aligned, preserve=[ALIGNED_TIME_COL])

    with tempfile.TemporaryDirectory(prefix="cicevse_host_power_only_") as tmp:
        tmp_dir = Path(tmp)
        host_tmp = tmp_dir / "host.csv"
        power_tmp = tmp_dir / "power.csv"
        host_aligned.copy().to_csv(host_tmp, index=False)
        power_aligned.copy().to_csv(power_tmp, index=False)
        parser = CICEVSEHeteroGraphParser(config)
        data = parser.parse([], [str(host_tmp)], [str(power_tmp)])

    _attach_multimodal_labels_to_graph(data, multimodal_labels, float(window_seconds))
    sort_evse_nodes(data)
    _ensure_communication_schema(data, args.network_feature_schema, sentinel_ev_node=True)
    data.parser_metadata["final_feature_scaling"] = "deferred_to_training_split"
    add_reverse_edges(data)
    _add_temporal_evse_edges(data)
    snapshot_count = int(data["evse"].time.unique().numel())
    scenario = class_name
    data.parser_metadata.update(
        {
            "scenario": scenario,
            "scenario_name": scenario,
            "state": state,
            "source_network_file": None,
            "window_seconds": window_seconds,
            "window_tag": window_tag(window_seconds),
            "active_class_list": CANONICAL_CLASS_NAMES,
            "canonical_class_mapping": CANONICAL_CLASS_TO_ID,
            "snapshot_count": snapshot_count,
            "boundary_control": "host/power-only graph built from filtered combined telemetry; no fabricated communication edges",
            "graph_source_type": "host_power_only",
            "has_network_edges": False,
            "has_host_features": not host_aligned.empty,
            "has_power_features": not power_aligned.empty,
            "label_source": "host_power_only",
            "network_label": "Benign",
            "feature_forward_fill_limit_seconds": config.max_host_power_carry_forward_seconds,
            "labels_forward_filled": False,
        }
    )
    data.parser_metadata["time_alignment_diagnostics"] = _time_alignment_diagnostics(
        network_aligned,
        host_aligned,
        power_aligned,
        data,
        float(window_seconds),
        "host_power_only",
    )
    output_name = f"{safe_name(class_name)}_{safe_name(state)}_{window_tag(window_seconds)}.pt"
    output_path = out_dir / output_name
    validate_graph_against_global_schema(
        data, args.network_feature_schema, args.export_validation, output_path
    )
    parser_saved_graph_diagnostics(data, scenario, state, output_path)
    manifest_entry = _graph_manifest_entry(data, output_path, scenario, state, snapshot_count)
    torch.save(data, output_path)
    return output_path, snapshot_count, manifest_entry


def build_scenario_graphs(args: argparse.Namespace) -> list[Path]:
    validate_requested_windows(args.windows)
    start_time = time.perf_counter()
    print("[1/5] Discovering input files")
    network_files = resolve_input_paths([args.network_dir])
    if not network_files:
        raise FileNotFoundError(f"No CSV files found in network directory: {args.network_dir}")
    print(f"  network scenario CSV files discovered: {len(network_files)}")
    audit_rows: list[dict[str, object]] = []
    destinations = set()
    for network_file in network_files:
        scenario_for_audit, state_for_audit = extract_scenario_state(network_file)
        cls_for_audit = canonical_attack_class(scenario_for_audit)
        if cls_for_audit == "Unknown":
            raise ValueError(f"Unrecognized network scenario: {network_file.name}")
        destination = (safe_name(scenario_for_audit), safe_name(state_for_audit))
        if destination in destinations:
            raise ValueError(f"Duplicate network capture: {destination}")
        destinations.add(destination)
        audit_rows.append(
            _audit_row(
                "raw_network_rows",
                network_file.name,
                cls_for_audit,
                _count_csv_rows(network_file),
                scenario_for_audit,
                state_for_audit,
            )
        )

    host_combined = load_combined_csv(
        resolve_single_csv(args.host_combined, "host_combined"),
        args.host_time_col,
        DEFAULT_HOST_FEATURE_CANDIDATES,
        use_all_numeric=args.all_host_features,
        allow_unknown_labels=getattr(args, "allow_unknown_labels", False),
    )
    power_combined = load_combined_csv(
        resolve_single_csv(args.power_combined, "power_combined"),
        args.power_time_col,
        DEFAULT_POWER_FEATURE_CANDIDATES,
        use_all_numeric=args.all_power_features,
        allow_unknown_labels=getattr(args, "allow_unknown_labels", False),
    )
    args.host_feature_columns = infer_combined_feature_columns(
        host_combined,
        args.host_time_col,
        DEFAULT_HOST_FEATURE_CANDIDATES,
        use_all_numeric=args.all_host_features,
    )
    _append_class_counts(
        audit_rows,
        "raw_host_rows",
        Path(args.host_combined).name,
        Counter(host_combined.get("canonical_attack_class", pd.Series(dtype=str)).tolist()),
    )
    _append_class_counts(
        audit_rows,
        "raw_power_rows",
        Path(args.power_combined).name,
        Counter(power_combined.get("canonical_attack_class", pd.Series(dtype=str)).tolist()),
    )

    args.power_feature_columns = infer_combined_feature_columns(
        power_combined,
        args.power_time_col,
        DEFAULT_POWER_FEATURE_CANDIDATES,
        use_all_numeric=args.all_power_features,
    )
    out_dir = Path(args.out_dir).expanduser()
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Choose an empty export directory: {out_dir}")

    print("[2/5] Building global network feature schema")
    network_schema = build_global_network_feature_schema(network_files)
    args.network_feature_schema = network_schema
    args.network_feature_columns = network_schema.numeric_feature_columns
    args.network_categorical_columns = network_schema.categorical_source_columns
    args.network_onehot_columns = network_schema.onehot_feature_columns
    args.export_validation = ExportValidationState()
    if getattr(args, "dry_run", False):
        print("[DRY-RUN] Global network feature schema inferred successfully.")
        print(f"[DRY-RUN] Host feature columns: {args.host_feature_columns}")
        print(f"[DRY-RUN] Power feature columns: {args.power_feature_columns}")
        print(
            f"[DRY-RUN] Network numeric feature columns: {network_schema.numeric_feature_columns[:30]}"
        )
        print(f"[DRY-RUN] Network categorical columns: {network_schema.categorical_source_columns}")
        print(
            f"[DRY-RUN] Network one-hot feature count: {len(network_schema.onehot_feature_columns)}"
        )
        print("[DRY-RUN] Stopping before graph/window generation; no output files written.")
        return []

    schema_path = write_global_schema(out_dir, network_schema, network_files)
    print(f"  global feature schema: {schema_path}")
    print(f"  global edge feature dimension: {len(network_schema.edge_attr_columns_after_export)}")

    print("[3/5] Processing scenarios, validating schemas, and exporting graphs")
    written: list[Path] = []
    graph_manifest_entries: list[dict[str, object]] = []
    graph_times: list[float] = []
    window_summaries: dict[float, dict[str, float]] = {
        float(window_seconds): {"scenarios": 0, "snapshots": 0} for window_seconds in args.windows
    }
    for idx, network_file in enumerate(network_files, start=1):
        scenario, state = extract_scenario_state(network_file)
        print(
            f"  network file {idx}/{len(network_files)}: {network_file.name} -> scenario={scenario}, state={state}"
        )
        host_filtered, host_match_status = filter_combined_by_scenario_state_with_status(
            host_combined, scenario, state, args.scenario_col, args.state_col, "host"
        )
        power_filtered, power_match_status = filter_combined_by_scenario_state_with_status(
            power_combined, scenario, state, args.scenario_col, args.state_col, "power"
        )
        print(f"    host_match_status={host_match_status}; power_match_status={power_match_status}")
        if host_filtered.empty:
            print(
                f"    warning: no host rows matched scenario={scenario!r}, state={state!r}; host features will use the parser's empty-modality handling for this graph"
            )
        if power_filtered.empty:
            print(
                f"    warning: no power rows matched scenario={scenario!r}, state={state!r}; power features will use the parser's empty-modality handling for this graph"
            )
        _append_class_counts(
            audit_rows,
            "filtered_host_rows_per_scenario",
            "host",
            Counter(host_filtered.get("canonical_attack_class", pd.Series(dtype=str)).tolist()),
            scenario,
            state,
            host_match_status,
        )
        _append_class_counts(
            audit_rows,
            "filtered_power_rows_per_scenario",
            "power",
            Counter(power_filtered.get("canonical_attack_class", pd.Series(dtype=str)).tolist()),
            scenario,
            state,
            power_match_status,
        )

        for window_seconds in args.windows:
            if window_seconds <= 0:
                raise ValueError(f"Window size must be positive, got {window_seconds}.")
            graph_start = time.perf_counter()
            path, snapshot_count, manifest_entry = build_one_scenario_window(
                network_file=network_file,
                host_filtered=host_filtered,
                power_filtered=power_filtered,
                args=args,
                window_seconds=window_seconds,
                out_dir=out_dir,
            )
            graph_times.append(time.perf_counter() - graph_start)
            written.append(path)
            graph_manifest_entries.append(manifest_entry)
            for class_name, count in manifest_entry.get("class_counts_by_graph", {}).items():
                audit_rows.append(
                    _audit_row(
                        "graph_snapshot_labels", path.name, class_name, int(count), scenario, state
                    )
                )
            summary = window_summaries[float(window_seconds)]
            summary["scenarios"] += 1
            summary["snapshots"] += snapshot_count

    print("[3b/5] Exporting host/power-only coverage graphs")
    for class_name in HOST_POWER_ONLY_CLASSES:
        for state in HOST_POWER_ONLY_STATES:
            for window_seconds in args.windows:
                graph_start = time.perf_counter()
                result = build_host_power_only_window(
                    class_name=class_name,
                    state=state,
                    host_combined=host_combined,
                    power_combined=power_combined,
                    args=args,
                    window_seconds=window_seconds,
                    out_dir=out_dir,
                )
                if result is None:
                    continue
                path, snapshot_count, manifest_entry = result
                graph_times.append(time.perf_counter() - graph_start)
                written.append(path)
                graph_manifest_entries.append(manifest_entry)
                for class_for_audit, count in manifest_entry.get(
                    "class_counts_by_graph", {}
                ).items():
                    audit_rows.append(
                        _audit_row(
                            "host_power_only_graph_labels",
                            path.name,
                            class_for_audit,
                            int(count),
                            class_name,
                            state,
                        )
                    )
                    audit_rows.append(
                        _audit_row(
                            "graph_snapshot_labels",
                            path.name,
                            class_for_audit,
                            int(count),
                            class_name,
                            state,
                        )
                    )
                summary = window_summaries[float(window_seconds)]
                summary["scenarios"] += 1
                summary["snapshots"] += snapshot_count

    export_time = time.perf_counter() - start_time
    print("[4/5] Export validation summary")
    print(f"  graphs validated and saved: {args.export_validation.graphs_exported}/{len(written)}")
    print("  validation timing: each graph is validated immediately before torch.save")
    print("[5/5] Completion summary")
    print()
    print(f"Network Scenario CSV Files    : {len(network_files)}")
    print(f"Graph Files Written           : {len(written)}")
    print(f"Node Types                    : {args.export_validation.expected_node_types}")
    print(f"Edge Types                    : {args.export_validation.expected_edge_types}")
    print(f"Node Feature Dimensions       : {args.export_validation.node_feature_dims}")
    print(f"Edge Feature Dimensions       : {args.export_validation.edge_feature_dims}")
    print(f"Global Edge Feature Dimension : {len(network_schema.edge_attr_columns_after_export)}")
    print(f"Unique Edge Dimensions Found  : {sorted(args.export_validation.edge_dims_found)}")
    print(f"Export Time Seconds           : {export_time:.2f}")
    print(
        f"Avg Validate+Save Seconds/Graph: {(sum(graph_times) / len(graph_times)) if graph_times else 0.0:.2f}"
    )
    print("Export Validation             : PASSED")
    print()
    print_window_summaries(args.windows, window_summaries, out_dir)
    write_parser_label_audit(out_dir, audit_rows)

    manifest_5s_path = out_dir / "graph_export_manifest_5s.json"
    manifest_5s = {
        "selected_graph_file_count": len(written),
        "graph_filenames": [path.name for path in written],
        "graphs": graph_manifest_entries,
        "label_counts": pd.DataFrame(audit_rows)
        .groupby(["stage", "class"])["count"]
        .sum()
        .reset_index()
        .to_dict(orient="records")
        if audit_rows
        else [],
        "edge_count_statistics": {
            "mean_communication_edges_per_snapshot": float(
                np.mean(
                    [
                        entry.get("communication_edges_per_snapshot", 0.0)
                        for entry in graph_manifest_entries
                    ]
                )
            )
            if graph_manifest_entries
            else 0.0,
            "median_communication_edges_per_snapshot": float(
                np.median(
                    [
                        entry.get("communication_edges_per_snapshot", 0.0)
                        for entry in graph_manifest_entries
                    ]
                )
            )
            if graph_manifest_entries
            else 0.0,
            "mean_network_present_fraction": float(
                np.mean(
                    [entry.get("network_present_fraction", 0.0) for entry in graph_manifest_entries]
                )
            )
            if graph_manifest_entries
            else 0.0,
            "mean_zero_network_edge_snapshot_fraction": float(
                np.mean(
                    [
                        entry.get("zero_network_edge_snapshot_fraction", 0.0)
                        for entry in graph_manifest_entries
                    ]
                )
            )
            if graph_manifest_entries
            else 0.0,
        },
        "feature_dimensions": {
            "node_feature_dimensions": args.export_validation.node_feature_dims,
            "edge_feature_dimensions": {
                str(key): value for key, value in args.export_validation.edge_feature_dims.items()
            },
        },
        "known_warnings": [],
    }
    manifest_5s_path.write_text(json.dumps(manifest_5s, indent=2, default=str), encoding="utf-8")
    print(f"  graph export manifest: {manifest_5s_path}")
    write_parser_diagnostic_reports(out_dir, graph_manifest_entries)
    write_final_parser_validation_report(out_dir, graph_manifest_entries, args.export_validation)

    if args.manifest_json:
        manifest_path = out_dir / "scenario_graph_manifest.json"
        manifest = {
            "network_dir": str(Path(args.network_dir).expanduser()),
            "host_combined": str(Path(args.host_combined).expanduser()),
            "power_combined": str(Path(args.power_combined).expanduser()),
            "windows": list(args.windows),
            "window_summaries": make_window_summary_payload(
                args.windows, window_summaries, out_dir
            ),
            "num_graphs": len(written),
            "graphs": [str(path) for path in written],
            "global_feature_schema": str(schema_path),
            "global_edge_feature_dimension": len(network_schema.edge_attr_columns_after_export),
            "unique_edge_dimensions_found": sorted(args.export_validation.edge_dims_found),
            "node_types": args.export_validation.expected_node_types,
            "edge_types": [
                list(edge_type) for edge_type in (args.export_validation.expected_edge_types or [])
            ],
            "node_feature_dimensions": args.export_validation.node_feature_dims,
            "edge_feature_dimensions": {
                str(key): value for key, value in args.export_validation.edge_feature_dims.items()
            },
            "export_time_seconds": export_time,
            "avg_graph_generation_seconds": (sum(graph_times) / len(graph_times))
            if graph_times
            else 0.0,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build per-scenario CICEVSE2024 HeteroData graphs from separate network CSVs."
    )
    parser.add_argument(
        "--network-dir",
        default="data/Network",
        help="Folder containing the 31 scenario network CSV files.",
    )
    parser.add_argument(
        "--host-combined",
        default="data/Host/EVSE-B-HPC-Kernel-Events-Combined.csv",
        help="Combined host CSV.",
    )
    parser.add_argument(
        "--power-combined",
        default="data/Power/EVSE-B-PowerCombined.csv",
        help="Combined power CSV.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/Graphs",
        help="Directory where per-scenario .pt graph files will be written.",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        type=float,
        default=list(DEFAULT_WINDOWS),
        help="Window size in seconds. The EVSE-B experiment uses 5.0.",
    )
    parser.add_argument(
        "--scenario-col",
        default="Attack",
        help="Scenario/attack column in host/power combined CSVs. Exact Attack matching is preferred when available.",
    )
    parser.add_argument(
        "--state-col", default="State", help="Operational state column in host/power combined CSVs."
    )
    parser.add_argument(
        "--network-label-col", default="is_attack", help="Network binary label column."
    )
    parser.add_argument(
        "--network-scenario-col",
        default="attack_class",
        help="Network scenario column to exclude from features.",
    )
    parser.add_argument("--host-time-col", default="time", help="Host combined timestamp column.")
    parser.add_argument("--power-time-col", default="time", help="Power combined timestamp column.")
    parser.add_argument(
        "--all-host-features",
        action="store_true",
        help="Use every numeric host counter. This is memory-heavy.",
    )
    parser.add_argument(
        "--all-power-features",
        action="store_true",
        help="Use every numeric power column instead of the compact default set.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Rows per pandas CSV chunk inside the base parser.",
    )
    parser.add_argument(
        "--objective",
        choices=("edge", "node", "both"),
        default="both",
        help="Where to attach labels.",
    )
    parser.add_argument(
        "--random-ev-features", action="store_true", help="Use random EV node features."
    )
    parser.add_argument(
        "--ev-feature-dim", type=int, default=1, choices=[1], help="EV node feature dimension."
    )
    parser.add_argument(
        "--include-mapping-metadata",
        action="store_true",
        help="Store IP/node mappings. This can be large.",
    )
    parser.add_argument(
        "--max-host-power-carry-forward-seconds",
        type=float,
        default=10.0,
        help="Optional maximum host/power telemetry forward-fill horizon in seconds. Network packet features are never forward-filled.",
    )
    parser.add_argument(
        "--manifest-json",
        action="store_true",
        help="Write scenario_graph_manifest.json beside outputs.",
    )
    parser.add_argument(
        "--trim-env-to-network-horizon",
        action=argparse.BooleanOptionalAction,
        default=TRIM_ENV_TO_NETWORK_HORIZON_DEFAULT,
        help="Trim host/power telemetry to each network scenario horizon plus context margin.",
    )
    parser.add_argument(
        "--env-context-margin-seconds",
        type=float,
        default=ENV_CONTEXT_MARGIN_SECONDS_DEFAULT,
        help="Context margin for host/power telemetry around network scenario horizons.",
    )
    parser.add_argument(
        "--allow-unknown-labels",
        action="store_true",
        default=False,
        help="Allow unknown attack/scenario labels instead of failing immediately. Intended for debugging only.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Load and validate files, print diagnostics, but do not write graph outputs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[Path]:
    return build_scenario_graphs(parse_args(argv))


if __name__ == "__main__":
    main()
