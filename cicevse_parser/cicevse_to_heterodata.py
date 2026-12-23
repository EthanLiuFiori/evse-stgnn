"""Parse CICEVSE2024 CSV files into a temporal PyG HeteroData graph.

The parser builds one heterogeneous graph with:
  - ev nodes: source/client IPs.
  - evse nodes: time-windowed charging-station snapshots keyed by
    (window_start, dst_ip).
  - (ev, communicates_with, evse) edges: aggregated network interactions.

The EVSE node design intentionally keys by both time and destination IP. That
preserves the src_ip/dst_ip edge mapping while still attaching host
and power state to each temporal station snapshot.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch_geometric.data import HeteroData

EdgeType = tuple[str, str, str]
EDGE_TYPE: EdgeType = ("ev", "communicates_with", "evse")

WINDOW_COL = "__window_start"
WINDOW_ID_COL = "__window_id"
WINDOW_START_SECONDS_COL = "__window_start_seconds"
MAX_COMPLETE_WINDOW_COUNT = 100_000
MAX_GRAPH_SNAPSHOT_COUNT = 100_000
EDGE_LABEL_COL = "__edge_label"
EVSE_SENTINEL_DST = "__evse_snapshot_without_network__"

CANONICAL_CLASS_NAMES = ["Benign", "DoS", "Reconnaissance", "Backdoor", "Cryptojacking"]
CANONICAL_CLASS_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_CLASS_NAMES)}
CLASS_PRIORITY = {
    "Benign": 0,
    "Reconnaissance": 1,
    "DoS": 2,
    "Cryptojacking": 3,
    "Backdoor": 4,
    "Unknown": -1,
}


def _normalize_attack_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonical_attack_class(value: object) -> str:
    """Map raw EVSE labels/scenario names to the canonical multiclass taxonomy."""

    text = _normalize_attack_text(value)
    if text in {
        "",
        "0",
        "false",
        "none",
        "benign",
        "normal",
        "no attack",
        "non attack",
        "nonattack",
    }:
        return "Benign"
    if text in {
        "dos",
        "ddos",
        "syn flood",
        "tcp flood",
        "udp flood",
        "icmp flood",
        "push ack flood",
        "synonymous ip flood",
        "icmp fragmentation",
    }:
        return "DoS"
    if text in {
        "recon",
        "reconnaissance",
        "port scan",
        "vulnerability scan",
        "vuln scan",
        "aggressive scan",
        "service detection",
        "serice detection",
        "os fingerprinting",
        "os scan",
        "syn stealth",
        "syn stealth scan",
    }:
        return "Reconnaissance"
    if text == "backdoor":
        return "Backdoor"
    if text in {"cryptojacking", "crypto jacking", "crypto"}:
        return "Cryptojacking"
    if any(token in text for token in ["flood", "fragmentation", "push ack", "synonymous ip"]):
        return "DoS"
    if any(token in text for token in ["scan", "fingerprinting", "service detection", "stealth"]):
        return "Reconnaissance"
    if "backdoor" in text:
        return "Backdoor"
    if "crypto" in text:
        return "Cryptojacking"
    return "Unknown"


def canonical_attack_id(value: object) -> int:
    return CANONICAL_CLASS_TO_ID.get(canonical_attack_class(value), -1)


def highest_priority_attack_class(values: Sequence[object]) -> str:
    best = "Benign"
    best_priority = CLASS_PRIORITY[best]
    for value in values:
        cls = (
            value
            if isinstance(value, str) and value in CLASS_PRIORITY
            else canonical_attack_class(value)
        )
        priority = CLASS_PRIORITY.get(cls, -1)
        if priority > best_priority:
            best = cls
            best_priority = priority
    return best


@dataclass
class CICEVSEParserConfig:
    """Configuration for parsing CICEVSE2024 into a temporal HeteroData graph."""

    window_seconds: float = 1.0
    chunksize: int | None = 200_000
    sample_rows: int = 5_000

    network_src_col: str = "src_ip"
    network_dst_col: str = "dst_ip"
    network_time_col: str = "bidirectional_first_seen_ms"
    network_label_col: str = "is_attack"
    network_scenario_col: str = "attack_class"
    network_feature_columns: Sequence[str] | None = None
    network_categorical_columns: Sequence[str] | None = None
    network_onehot_columns: Sequence[str] | None = None
    max_onehot_categories: int = 64

    host_time_col: str | None = "time"
    host_feature_columns: Sequence[str] | None = None

    power_time_col: str = "time"
    power_feature_columns: Sequence[str] | None = None
    max_host_power_carry_forward_seconds: float | None = 10.0
    max_complete_window_count: int = 100_000
    max_graph_snapshot_count: int = 100_000
    use_observed_windows_only_for_host_power_only: bool = True

    objective: Literal["edge", "node", "both"] = "both"
    ev_feature_dim: int = 1
    random_ev_features: bool = False
    random_seed: int = 13
    missing_node_label: int = 0
    include_mapping_metadata: bool = False
    feature_scaling: Literal["minmax", "none"] = "minmax"

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if self.chunksize is not None and self.chunksize <= 0:
            raise ValueError("chunksize must be positive or None.")
        if self.ev_feature_dim <= 0:
            raise ValueError("ev_feature_dim must be positive.")
        if self.feature_scaling not in {"minmax", "none"}:
            raise ValueError("feature_scaling must be either 'minmax' or 'none'.")
        if (
            self.max_host_power_carry_forward_seconds is not None
            and self.max_host_power_carry_forward_seconds < 0
        ):
            raise ValueError("max_host_power_carry_forward_seconds must be non-negative or None.")
        if self.max_complete_window_count <= 0:
            raise ValueError("max_complete_window_count must be positive.")
        if self.max_graph_snapshot_count <= 0:
            raise ValueError("max_graph_snapshot_count must be positive.")


@dataclass
class AggregatedNetwork:
    frame: pd.DataFrame
    src_col: str
    dst_col: str
    numeric_feature_columns: list[str]
    categorical_feature_columns: list[str]


@dataclass
class AggregatedTimeSeries:
    frame: pd.DataFrame
    feature_columns: list[str]


def canonicalize_column(name: object) -> str:
    """Convert CSV column names to stable lower snake_case names."""

    text = str(name).strip().lower()
    text = text.replace("%", "pct")
    text = re.sub(r"[^0-9a-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize DataFrame columns and disambiguate duplicates."""

    counts: dict[str, int] = {}
    columns: list[str] = []
    for col in df.columns:
        base = canonicalize_column(col)
        counts[base] = counts.get(base, 0) + 1
        columns.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    df = df.copy()
    df.columns = columns
    return df


def normalize_column_list(columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    return [canonicalize_column(col) for col in columns]


def resolve_input_paths(paths: Sequence[str]) -> list[Path]:
    """Resolve files, directories, and glob patterns to CSV paths."""

    resolved: list[Path] = []
    for raw_path in paths:
        expanded = Path(raw_path).expanduser()
        if any(mark in raw_path for mark in "*?[]"):
            resolved.extend(Path(match) for match in glob.glob(raw_path))
        elif expanded.is_dir():
            resolved.extend(sorted(expanded.glob("*.csv")))
        else:
            resolved.append(expanded)

    csv_paths = [path for path in resolved if path.suffix.lower() == ".csv"]
    missing = [str(path) for path in csv_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing CSV path(s): {missing}")
    return sorted(dict.fromkeys(csv_paths))


def read_csv_sample(paths: Sequence[Path], nrows: int) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        try:
            sample = pd.read_csv(path, nrows=nrows, low_memory=False)
        except pd.errors.EmptyDataError:
            continue
        frames.append(canonicalize_columns(sample))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def iter_csv_chunks(path: Path, chunksize: int | None) -> Iterator[pd.DataFrame]:
    if chunksize is None:
        yield canonicalize_columns(pd.read_csv(path, low_memory=False))
        return

    reader = pd.read_csv(path, chunksize=chunksize, low_memory=False)
    for chunk in reader:
        yield canonicalize_columns(chunk)


def resolve_column(
    columns: Iterable[str],
    preferred: str | None,
    aliases: Sequence[str],
    role: str,
    required: bool = True,
) -> str | None:
    available = set(columns)
    candidates: list[str] = []
    if preferred:
        candidates.append(canonicalize_column(preferred))
    candidates.extend(canonicalize_column(alias) for alias in aliases)

    for candidate in candidates:
        if candidate in available:
            return candidate

    if required:
        raise ValueError(
            f"Could not find {role} column. Tried {candidates}; available columns "
            f"include {sorted(available)[:25]}."
        )
    return None


def infer_timestamp_column(columns: Iterable[str], preferred: str | None, role: str) -> str:
    return resolve_column(
        columns=columns,
        preferred=preferred,
        aliases=(
            "requested_timestamp",
            "timestamp",
            "time",
            "datetime",
            "date_time",
            "flow_start_time",
            "start_time",
            "bidirectional_first_seen_ms",
            "bidirectional_last_seen_ms",
            "src2dst_first_seen_ms",
            "dst2src_first_seen_ms",
            "first_seen_ms",
            "last_seen_ms",
            "ts",
            "sequence",
            "seq",
        ),
        role=role,
        required=True,
    )


def numeric_like_columns(
    sample: pd.DataFrame, exclude: Iterable[str], min_valid_ratio: float = 0.8
) -> list[str]:
    excluded = set(exclude)
    selected: list[str] = []
    for col in sample.columns:
        if col in excluded:
            continue
        numeric = pd.to_numeric(sample[col], errors="coerce")
        if len(numeric) and numeric.notna().mean() >= min_valid_ratio:
            selected.append(col)
    return selected


def categorical_like_columns(
    sample: pd.DataFrame,
    exclude: Iterable[str],
    max_categories: int,
) -> list[str]:
    excluded = set(exclude)
    selected: list[str] = []
    for col in sample.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(sample[col]):
            continue
        nunique = sample[col].dropna().astype(str).nunique()
        if 1 <= nunique <= max_categories:
            selected.append(col)
    return selected


def coerce_timestamp_seconds(series: pd.Series) -> pd.Series:
    """Return timestamps as floating-point seconds.

    Numeric timestamps are accepted as seconds, milliseconds, microseconds, or
    nanoseconds using magnitude heuristics. String timestamps are parsed as UTC.
    """

    numeric = pd.to_numeric(series, errors="coerce")
    numeric_valid_ratio = numeric.notna().mean() if len(numeric) else 0.0
    if numeric_valid_ratio >= 0.8:
        median_abs = numeric.dropna().abs().median()
        if median_abs >= 1e17:
            scale = 1e9
        elif median_abs >= 1e14:
            scale = 1e6
        elif median_abs >= 1e11:
            scale = 1e3
        else:
            scale = 1.0
        return numeric.astype("float64") / scale

    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    seconds = pd.Series(np.nan, index=series.index, dtype="float64")
    valid = parsed.notna()
    if valid.any():
        ns_values = parsed.loc[valid].to_numpy(dtype="datetime64[ns]").astype("int64")
        seconds.loc[valid] = ns_values.astype("float64") / 1e9
    return seconds


def add_window_column(df: pd.DataFrame, time_col: str, window_seconds: float) -> pd.DataFrame:
    seconds = coerce_timestamp_seconds(df[time_col])
    valid = seconds.notna() & np.isfinite(seconds)
    if not valid.any():
        return df.iloc[0:0].copy()

    out = df.loc[valid].copy()
    valid_seconds = seconds.loc[valid].astype("float64")
    out[WINDOW_COL] = np.floor(valid_seconds / window_seconds) * window_seconds
    return out


def label_to_binary(series: pd.Series) -> pd.Series:
    """Map Attack/Benign style labels to 1/0 without row-wise Python loops."""

    canonical = series.map(canonical_attack_class)
    known_multiclass = canonical.ne("Unknown")
    if known_multiclass.any():
        return canonical.ne("Benign").astype("int64")

    numeric = pd.to_numeric(series, errors="coerce")
    numeric_valid_ratio = numeric.notna().mean() if len(numeric) else 0.0
    if numeric_valid_ratio >= 0.8:
        return (numeric.fillna(0) > 0).astype("int64")

    text = series.fillna("").astype(str).str.strip().str.lower()
    benign = text.isin({"benign", "normal", "0", "false", "non_attack", "nonattack"})
    attack = text.isin({"attack", "attacked", "malicious", "anomaly", "1", "true"})
    contains_attack = text.str.contains(
        "attack|dos|ddos|recon|scan|spoof|brute|mitm|fuzz|backdoor|crypto", regex=True
    )
    return pd.Series(
        np.select([benign, attack | contains_attack], [0, 1], default=0),
        index=series.index,
        dtype="int64",
    )


def defragment_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a physically consolidated DataFrame for wide groupby workloads."""

    if df.empty:
        return df.copy()
    return pd.DataFrame({col: df[col].to_numpy(copy=True) for col in df.columns})


def _window_series_from_frames(frames: Sequence[pd.DataFrame]) -> list[pd.Series]:
    windows: list[pd.Series] = []
    for frame in frames:
        if WINDOW_COL in frame.columns and not frame.empty:
            series = pd.to_numeric(frame[WINDOW_COL], errors="coerce")
            series = series[series.notna() & np.isfinite(series)]
            if not series.empty:
                windows.append(series.astype("float64"))
    return windows


def observed_window_grid(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Create a grid from observed modality buckets only; no gap filling."""

    windows = _window_series_from_frames(frames)
    if not windows:
        return pd.DataFrame(columns=[WINDOW_COL])
    observed = (
        pd.concat(windows, ignore_index=True).drop_duplicates().sort_values().reset_index(drop=True)
    )
    return pd.DataFrame({WINDOW_COL: observed.astype("float64")})


def complete_window_grid(
    frames: Sequence[pd.DataFrame],
    window_seconds: float,
    max_window_count: int = MAX_COMPLETE_WINDOW_COUNT,
    context: str = "",
) -> pd.DataFrame:
    """Create a complete bucket index covering all modality windows, with allocation guardrails."""

    windows = _window_series_from_frames(frames)
    if not windows:
        return pd.DataFrame(columns=[WINDOW_COL])

    all_windows = pd.concat(windows, ignore_index=True)
    start = np.floor(float(all_windows.min()) / window_seconds) * window_seconds
    end = np.floor(float(all_windows.max()) / window_seconds) * window_seconds
    count = int(round((end - start) / window_seconds)) + 1
    if count > int(max_window_count):
        diagnostics = []
        for idx, series in enumerate(windows):
            diagnostics.append(
                {
                    "frame_index": idx,
                    "row_count": int(series.size),
                    "min_window": float(series.min()),
                    "max_window": float(series.max()),
                    "duration_seconds": float(series.max() - series.min()),
                    "observed_window_count": int(series.nunique()),
                }
            )
        where = f" for {context}" if context else ""
        raise ValueError(
            f"Refusing to create {count:,} complete windows{where} from start={start}, end={end}, "
            f"window_seconds={window_seconds}. This indicates timestamp misalignment. "
            f"Diagnostics: {diagnostics}"
        )
    grid = start + np.arange(count, dtype=np.float64) * window_seconds
    return pd.DataFrame({WINDOW_COL: grid})


def sanitize_numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=df.index)
    present = [col for col in columns if col in df.columns]
    values = df.reindex(columns=columns, fill_value=0)
    values[present] = values[present].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def dataframe_feature_diagnostics(
    raw_features: pd.DataFrame, columns: Sequence[str], scaled: np.ndarray
) -> dict[str, object]:
    """Summarize EVSE feature quality before and after parser scaling."""

    if not columns:
        return {
            "feature_columns": [],
            "feature_nonzero_fraction_before_scaling": 0.0,
            "feature_nonzero_fraction_after_scaling": 0.0,
            "all_zero_columns_before_scaling": [],
            "all_zero_columns_after_scaling": [],
            "constant_columns_before_scaling": [],
            "constant_columns_after_scaling": [],
        }

    raw = (
        sanitize_numeric_frame(raw_features, columns)
        if len(raw_features)
        else pd.DataFrame(columns=columns)
    )
    raw_values = (
        raw.to_numpy(dtype=np.float32)
        if len(raw)
        else np.zeros((0, len(columns)), dtype=np.float32)
    )
    scaled_values = np.asarray(scaled, dtype=np.float32)

    def _all_zero_cols(values: np.ndarray) -> list[str]:
        if values.size == 0:
            return list(columns)
        return [columns[idx] for idx in range(values.shape[1]) if bool(np.all(values[:, idx] == 0))]

    def _constant_cols(values: np.ndarray) -> list[str]:
        if values.size == 0:
            return list(columns)
        return [
            columns[idx] for idx in range(values.shape[1]) if bool(np.nanstd(values[:, idx]) == 0)
        ]

    return {
        "feature_columns": list(columns),
        "feature_nonzero_fraction_before_scaling": float(
            np.count_nonzero(raw_values) / max(1, raw_values.size)
        ),
        "feature_nonzero_fraction_after_scaling": float(
            np.count_nonzero(scaled_values) / max(1, scaled_values.size)
        ),
        "all_zero_columns_before_scaling": _all_zero_cols(raw_values),
        "all_zero_columns_after_scaling": _all_zero_cols(scaled_values),
        "constant_columns_before_scaling": _constant_cols(raw_values),
        "constant_columns_after_scaling": _constant_cols(scaled_values),
    }


def print_parser_evse_diagnostics(diagnostics: dict[str, object]) -> None:
    print("\nParser EVSE Feature Diagnostics")
    for key in (
        "scenario_name",
        "raw_network_rows",
        "raw_host_rows",
        "raw_power_rows",
        "matched_evse_rows_after_timestamp_join",
        "unmatched_fraction",
        "feature_nonzero_fraction_before_scaling",
        "feature_nonzero_fraction_after_scaling",
        "all_zero_columns_before_scaling",
        "all_zero_columns_after_scaling",
        "constant_columns_before_scaling",
        "constant_columns_after_scaling",
        "edge_label_counts",
        "node_label_counts",
        "feature_source_status",
    ):
        if key in diagnostics:
            print(f"  {key}: {diagnostics[key]}")
    if (
        float(diagnostics.get("unmatched_fraction", 0.0)) > 0.50
        and int(diagnostics.get("raw_host_rows", 0)) + int(diagnostics.get("raw_power_rows", 0)) > 0
    ):
        print(
            "  warning: high EVSE telemetry unmatched fraction; likely parser timestamp/join issue."
        )


def minmax_scale(df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    if len(df) == 0:
        return np.empty((0, len(columns)), dtype=np.float32)
    if not columns:
        return np.empty((len(df), 0), dtype=np.float32)

    values = sanitize_numeric_frame(df, columns).to_numpy(dtype=np.float64)
    if values.shape[0] == 0:
        return values.astype(np.float32)
    return MinMaxScaler().fit_transform(values).astype(np.float32)


def minmax_scale_tensor_columns(values: torch.Tensor, columns: Sequence[int]) -> torch.Tensor:
    """Scale selected tensor columns to [0, 1] without touching other columns."""

    if values.numel() == 0 or not columns:
        return values

    out = values.clone().to(torch.float32)
    col_idx = torch.tensor(list(columns), dtype=torch.long, device=out.device)
    selected = out[:, col_idx]
    col_min = selected.min(dim=0).values
    col_max = selected.max(dim=0).values
    denom = (col_max - col_min).clamp_min(torch.finfo(out.dtype).eps)
    out[:, col_idx] = ((selected - col_min) / denom).clamp(0.0, 1.0)
    return out


def prepare_heterodata_for_export(
    data: HeteroData,
    edge_type: EdgeType = EDGE_TYPE,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    scaling: Literal["minmax", "none"] = "minmax",
    generate_reverse_edges: bool = True,
) -> HeteroData:
    """Finalize a combined graph with descriptive chronological masks.

    This function is intentionally called immediately before saving. It performs
    the final standardized-feature pass, sorts EVSE temporal snapshot nodes by
    their window timestamp, remaps edge targets to the sorted EVSE ids, and
    attaches 70/10/20 chronological train/val/test masks.
    """

    if "evse" not in data.node_types:
        raise ValueError("Expected data['evse'] to exist before export.")
    if not hasattr(data["evse"], "time"):
        raise ValueError(
            "Expected data['evse'].time to contain window_start timestamps before export."
        )

    if scaling == "minmax":
        _standardize_continuous_features(data, edge_type)
    elif scaling != "none":
        raise ValueError("scaling must be either 'minmax' or 'none'.")
    sort_evse_nodes(data)
    _attach_chronological_masks(data, train_ratio, val_ratio, test_ratio)
    if generate_reverse_edges:
        add_reverse_edges(data)

    if hasattr(data, "parser_metadata"):
        data.parser_metadata["chronological_split"] = {
            "node_type": "evse",
            "time_attr": "time",
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "train_nodes": int(data["evse"].train_mask.sum().item()),
            "val_nodes": int(data["evse"].val_mask.sum().item()),
            "test_nodes": int(data["evse"].test_mask.sum().item()),
        }
        data.parser_metadata["final_feature_scaling"] = (
            "none"
            if scaling == "none"
            else {
                "scaler": "MinMaxScaler equivalent per tensor column",
                "evse_x": "all columns treated as continuous",
                "edge_attr": "continuous network/timestamp columns scaled; one-hot categorical columns preserved",
            }
        )
    return data


def reverse_edge_type(edge_type: EdgeType) -> EdgeType:
    src_type, relation, dst_type = edge_type
    return (dst_type, f"rev_{relation}", src_type)


def add_reverse_edges(data: HeteroData) -> None:
    """Add reverse relations for every existing heterogeneous edge relation.

    Connectivity and edge attributes are mirrored. Label tensors are deliberately
    not copied onto reverse relations so the original supervision surface remains
    unchanged.
    """

    generated: list[tuple[str, str, str]] = []
    for edge_type in list(data.edge_types):
        if edge_type[1].startswith("rev_"):
            continue
        edge_store = data[edge_type]
        if not hasattr(edge_store, "edge_index"):
            continue
        rev_type = reverse_edge_type(edge_type)
        if rev_type in data.edge_types:
            continue

        edge_index = edge_store.edge_index
        data[rev_type].edge_index = edge_index.flip(0).clone()
        num_edges = int(edge_index.size(1))
        for key, value in edge_store.items():
            if key in {"edge_index", "y"}:
                continue
            if torch.is_tensor(value) and value.dim() >= 1 and value.size(0) == num_edges:
                data[rev_type][key] = value.clone()
        generated.append(rev_type)

    if generated and hasattr(data, "parser_metadata"):
        data.parser_metadata["reverse_edge_generation"] = {
            "strategy": "automatic mirror of every non-reverse heterogeneous relation",
            "generated_edge_types": [list(edge_type) for edge_type in generated],
            "labels": "not copied to reverse relations",
        }


def _standardize_continuous_features(data: HeteroData, edge_type: EdgeType) -> None:
    if hasattr(data["evse"], "x"):
        evse_x = data["evse"].x
        data["evse"].x = minmax_scale_tensor_columns(evse_x, range(evse_x.size(1)))

    if edge_type not in data.edge_types or not hasattr(data[edge_type], "edge_attr"):
        return

    edge_attr = data[edge_type].edge_attr
    metadata = getattr(data, "parser_metadata", {})
    attr_cols = list(metadata.get("edge_attr_columns", [])) if isinstance(metadata, dict) else []
    categorical_cols = (
        set(metadata.get("network_categorical_feature_columns", []))
        if isinstance(metadata, dict)
        else set()
    )

    if attr_cols and len(attr_cols) == edge_attr.size(1):
        continuous_idx = [idx for idx, name in enumerate(attr_cols) if name not in categorical_cols]
    else:
        continuous_idx = list(range(edge_attr.size(1)))
    data[edge_type].edge_attr = minmax_scale_tensor_columns(edge_attr, continuous_idx)


def sort_evse_nodes(data: HeteroData) -> None:
    evse_time = data["evse"].time
    if evse_time.dim() != 1:
        raise ValueError("Expected data['evse'].time to be a 1D tensor.")

    num_evse = evse_time.numel()
    permutation = torch.argsort(evse_time, stable=True)
    inverse_permutation = torch.empty_like(permutation)
    inverse_permutation[permutation] = torch.arange(
        num_evse, device=permutation.device, dtype=permutation.dtype
    )

    for key, value in list(data["evse"].items()):
        if torch.is_tensor(value) and value.dim() >= 1 and value.size(0) == num_evse:
            data["evse"][key] = value[permutation]

    for graph_edge_type in data.edge_types:
        if graph_edge_type[-1] != "evse":
            continue
        edge_store = data[graph_edge_type]
        if not hasattr(edge_store, "edge_index") or edge_store.edge_index.numel() == 0:
            continue
        edge_index = edge_store.edge_index.clone()
        edge_index[1] = inverse_permutation.to(edge_index.device)[edge_index[1]]
        edge_store.edge_index = edge_index


def _attach_chronological_masks(
    data: HeteroData,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> None:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    num_evse = data["evse"].time.numel()
    train_end = int(num_evse * train_ratio)
    val_end = train_end + int(num_evse * val_ratio)

    device = data["evse"].time.device
    train_mask = torch.zeros(num_evse, dtype=torch.bool, device=device)
    val_mask = torch.zeros(num_evse, dtype=torch.bool, device=device)
    test_mask = torch.zeros(num_evse, dtype=torch.bool, device=device)

    train_mask[:train_end] = True
    val_mask[train_end:val_end] = True
    test_mask[val_end:] = True

    data["evse"].train_mask = train_mask
    data["evse"].val_mask = val_mask
    data["evse"].test_mask = test_mask


class CICEVSEHeteroGraphParser:
    """Parser that returns a single temporal HeteroData object."""

    def __init__(self, config: CICEVSEParserConfig | None = None) -> None:
        self.config = config or CICEVSEParserConfig()

    def parse(
        self,
        network_paths: Sequence[str],
        host_paths: Sequence[str],
        power_paths: Sequence[str],
    ) -> HeteroData:
        network_files = resolve_input_paths(network_paths)
        host_files = resolve_input_paths(host_paths) if host_paths else []
        power_files = resolve_input_paths(power_paths) if power_paths else []

        network = self._aggregate_network(network_files)
        host = self._aggregate_host(host_files)
        power = self._aggregate_power(power_files)
        return self._build_heterodata(network, host, power)

    def _aggregate_network(self, paths: Sequence[Path]) -> AggregatedNetwork:
        if not paths:
            empty = pd.DataFrame(columns=[WINDOW_COL, "src_ip", "dst_ip", EDGE_LABEL_COL])
            return AggregatedNetwork(empty, "src_ip", "dst_ip", [], [])

        sample = read_csv_sample(paths, self.config.sample_rows)
        if sample.empty:
            empty = pd.DataFrame(columns=[WINDOW_COL, "src_ip", "dst_ip", EDGE_LABEL_COL])
            return AggregatedNetwork(empty, "src_ip", "dst_ip", [], [])

        src_col = resolve_column(
            sample.columns,
            self.config.network_src_col,
            aliases=("source_ip", "srcip", "src_ip_addr", "ip_src"),
            role="network source IP",
        )
        dst_col = resolve_column(
            sample.columns,
            self.config.network_dst_col,
            aliases=("destination_ip", "dstip", "dst_ip_addr", "ip_dst"),
            role="network destination IP",
        )
        time_col = infer_timestamp_column(
            sample.columns, self.config.network_time_col, "network timestamp"
        )
        label_col = resolve_column(
            sample.columns,
            self.config.network_label_col,
            aliases=("is_attack", "label", "class", "attack_label", "binary_label", "target"),
            role="network label",
            required=False,
        )
        scenario_col = resolve_column(
            sample.columns,
            self.config.network_scenario_col,
            aliases=(
                "attack_class",
                "scenario",
                "attack",
                "attack_type",
                "category",
                "scenario_type",
            ),
            role="network scenario",
            required=False,
        )

        excluded = {
            src_col,
            dst_col,
            time_col,
            label_col,
            scenario_col,
            WINDOW_COL,
            EDGE_LABEL_COL,
            "source_csv",
        }
        excluded.discard(None)
        numeric_cols = normalize_column_list(self.config.network_feature_columns)
        if numeric_cols is None:
            numeric_cols = numeric_like_columns(sample, excluded)

        categorical_cols = normalize_column_list(self.config.network_categorical_columns)
        if categorical_cols is None:
            categorical_cols = categorical_like_columns(
                sample, excluded | set(numeric_cols), self.config.max_onehot_categories
            )

        fixed_onehot_cols = normalize_column_list(self.config.network_onehot_columns)
        fixed_onehot_set = set(fixed_onehot_cols or [])

        parts: list[pd.DataFrame] = []
        onehot_columns_seen: set[str] = set(fixed_onehot_cols or [])
        key_cols = [WINDOW_COL, src_col, dst_col]

        for path in paths:
            for chunk in iter_csv_chunks(path, self.config.chunksize):
                if chunk.empty:
                    continue
                chunk = add_window_column(chunk, time_col, self.config.window_seconds)
                if chunk.empty:
                    continue

                missing_keys = [col for col in (src_col, dst_col) if col not in chunk.columns]
                if missing_keys:
                    raise ValueError(f"{path} is missing required network columns: {missing_keys}")

                chunk[src_col] = chunk[src_col].fillna("unknown_src").astype(str)
                chunk[dst_col] = chunk[dst_col].fillna("unknown_dst").astype(str)

                numeric_values = sanitize_numeric_frame(chunk, numeric_cols)
                numeric_grouped = (
                    pd.concat([chunk[key_cols], numeric_values], axis=1)
                    .groupby(key_cols, sort=False, observed=True)[numeric_cols]
                    .sum()
                )

                grouped_frames = [numeric_grouped]
                present_cats = [col for col in categorical_cols if col in chunk.columns]
                if present_cats or fixed_onehot_cols:
                    if present_cats:
                        cat_values = chunk[present_cats].fillna("missing").astype(str)
                        encoded = pd.get_dummies(cat_values, prefix=present_cats, dtype=np.float32)
                        encoded.columns = [canonicalize_column(col) for col in encoded.columns]
                    else:
                        encoded = pd.DataFrame(index=chunk.index)

                    if fixed_onehot_cols is not None:
                        unexpected = sorted(set(encoded.columns) - fixed_onehot_set)
                        if unexpected:
                            raise ValueError(
                                "Network categorical encoder saw columns outside the global schema: "
                                f"{unexpected[:20]}. Rebuild the global parser schema before export."
                            )
                        encoded = encoded.reindex(columns=fixed_onehot_cols, fill_value=0.0)
                    else:
                        onehot_columns_seen.update(encoded.columns)

                    if len(encoded.columns):
                        cat_grouped = (
                            pd.concat([chunk[key_cols], encoded], axis=1)
                            .groupby(key_cols, sort=False, observed=True)[list(encoded.columns)]
                            .max()
                        )
                        grouped_frames.append(cat_grouped)

                if label_col and label_col in chunk.columns:
                    labels = label_to_binary(chunk[label_col])
                else:
                    labels = pd.Series(0, index=chunk.index, dtype="int64")
                label_grouped = (
                    pd.concat([chunk[key_cols], labels.rename(EDGE_LABEL_COL)], axis=1)
                    .groupby(key_cols, sort=False, observed=True)[EDGE_LABEL_COL]
                    .max()
                )
                grouped_frames.append(label_grouped)

                part = pd.concat(grouped_frames, axis=1).reset_index()
                parts.append(part)

        if not parts:
            onehot_cols = list(fixed_onehot_cols or sorted(onehot_columns_seen))
            columns = key_cols + numeric_cols + onehot_cols + [EDGE_LABEL_COL]
            return AggregatedNetwork(
                pd.DataFrame(columns=columns), src_col, dst_col, numeric_cols, onehot_cols
            )

        combined = defragment_frame(pd.concat(parts, ignore_index=True, sort=False).fillna(0.0))
        onehot_cols = list(
            fixed_onehot_cols
            or sorted(col for col in combined.columns if col in onehot_columns_seen)
        )
        for col in onehot_cols:
            if col not in combined.columns:
                combined[col] = 0.0
        agg_spec = {col: "sum" for col in numeric_cols if col in combined.columns}
        agg_spec.update({col: "max" for col in onehot_cols})
        agg_spec[EDGE_LABEL_COL] = "max"

        grouped = combined.groupby(key_cols, sort=True, observed=True).agg(agg_spec)
        final = pd.concat(
            [
                grouped.index.to_frame(index=False).reset_index(drop=True),
                defragment_frame(grouped.reset_index(drop=True)),
            ],
            axis=1,
        )
        final[EDGE_LABEL_COL] = final[EDGE_LABEL_COL].astype("int64")
        return AggregatedNetwork(final, src_col, dst_col, numeric_cols, onehot_cols)

    def _aggregate_host(self, paths: Sequence[Path]) -> AggregatedTimeSeries:
        if not paths:
            return AggregatedTimeSeries(pd.DataFrame(columns=[WINDOW_COL]), [])

        sample = read_csv_sample(paths, self.config.sample_rows)
        feature_cols = normalize_column_list(self.config.host_feature_columns)
        if sample.empty:
            feature_cols = feature_cols or []
            return AggregatedTimeSeries(
                pd.DataFrame(columns=[WINDOW_COL] + feature_cols), feature_cols
            )

        time_col = infer_timestamp_column(
            sample.columns, self.config.host_time_col, "host timestamp/sequence"
        )
        if feature_cols is None:
            feature_cols = numeric_like_columns(sample, exclude={time_col, WINDOW_COL})

        parts: list[pd.DataFrame] = []
        for path in paths:
            for chunk in iter_csv_chunks(path, self.config.chunksize):
                if chunk.empty:
                    continue
                chunk = add_window_column(chunk, time_col, self.config.window_seconds)
                if chunk.empty:
                    continue
                values = sanitize_numeric_frame(chunk, feature_cols)
                grouped = (
                    pd.concat([chunk[[WINDOW_COL]], values], axis=1)
                    .groupby(WINDOW_COL, sort=False, observed=True)[feature_cols]
                    .sum()
                    .reset_index()
                )
                parts.append(grouped)

        if not parts:
            return AggregatedTimeSeries(
                pd.DataFrame(columns=[WINDOW_COL] + feature_cols), feature_cols
            )

        combined = pd.concat(parts, ignore_index=True, sort=False).fillna(0.0)
        final = (
            combined.groupby(WINDOW_COL, sort=True, observed=True)[feature_cols].sum().reset_index()
        )
        return AggregatedTimeSeries(final, feature_cols)

    def _aggregate_power(self, paths: Sequence[Path]) -> AggregatedTimeSeries:
        if not paths:
            return AggregatedTimeSeries(pd.DataFrame(columns=[WINDOW_COL]), [])

        sample = read_csv_sample(paths, self.config.sample_rows)
        feature_cols = normalize_column_list(self.config.power_feature_columns)
        if sample.empty:
            feature_cols = feature_cols or []
            return AggregatedTimeSeries(
                pd.DataFrame(columns=[WINDOW_COL] + feature_cols), feature_cols
            )

        time_col = infer_timestamp_column(
            sample.columns, self.config.power_time_col, "power timestamp"
        )
        if feature_cols is None:
            preferred = [
                "power_mw",
                "current_ma",
                "shunt_voltage",
                "shunt_voltage_mv",
                "bus_voltage",
                "bus_voltage_v",
            ]
            available_preferred = [col for col in preferred if col in sample.columns]
            feature_cols = available_preferred or numeric_like_columns(
                sample, exclude={time_col, WINDOW_COL}
            )

        sum_parts: list[pd.DataFrame] = []
        count_parts: list[pd.DataFrame] = []
        for path in paths:
            for chunk in iter_csv_chunks(path, self.config.chunksize):
                if chunk.empty:
                    continue
                chunk = add_window_column(chunk, time_col, self.config.window_seconds)
                if chunk.empty:
                    continue
                values = (
                    chunk.reindex(columns=feature_cols)
                    .apply(pd.to_numeric, errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                )
                sum_grouped = values.groupby(chunk[WINDOW_COL], sort=False, observed=True).sum(
                    min_count=1
                )
                count_grouped = values.groupby(chunk[WINDOW_COL], sort=False, observed=True).count()
                sum_grouped.index.name = WINDOW_COL
                count_grouped.index.name = WINDOW_COL
                sum_parts.append(sum_grouped.reset_index())
                count_parts.append(count_grouped.reset_index())

        if not sum_parts:
            return AggregatedTimeSeries(
                pd.DataFrame(columns=[WINDOW_COL] + feature_cols), feature_cols
            )

        total_sum = pd.concat(sum_parts, ignore_index=True, sort=False).fillna(0.0)
        total_count = pd.concat(count_parts, ignore_index=True, sort=False).fillna(0.0)
        sum_final = total_sum.groupby(WINDOW_COL, sort=True, observed=True)[feature_cols].sum()
        count_final = total_count.groupby(WINDOW_COL, sort=True, observed=True)[feature_cols].sum()
        mean_final = (sum_final / count_final.replace(0, np.nan)).fillna(0.0).reset_index()
        return AggregatedTimeSeries(mean_final, feature_cols)

    def _build_heterodata(
        self,
        network: AggregatedNetwork,
        host: AggregatedTimeSeries,
        power: AggregatedTimeSeries,
    ) -> HeteroData:
        data = HeteroData()

        env = self._merge_evse_environment(host, power)
        host_power_only = network.frame.empty and not env.empty
        if host_power_only and self.config.use_observed_windows_only_for_host_power_only:
            window_grid = observed_window_grid([host.frame, power.frame])
            grid_mode = "observed_only"
        else:
            window_grid = complete_window_grid(
                [network.frame, env],
                self.config.window_seconds,
                max_window_count=self.config.max_complete_window_count,
                context="host_power_only" if host_power_only else "network_scenario",
            )
            grid_mode = "complete_grid"
        env_before_fill = env.copy()
        if not window_grid.empty:
            env_before_fill = window_grid.merge(env, on=WINDOW_COL, how="left", sort=True)
            env = env_before_fill.copy()
            feature_cols_for_fill = host.feature_columns + power.feature_columns
            env[feature_cols_for_fill] = self._forward_fill_environment_features(
                env[feature_cols_for_fill], env[WINDOW_COL]
            )
        evse_nodes = self._make_evse_nodes(network.frame, env, network.dst_col)
        if len(evse_nodes) > int(self.config.max_graph_snapshot_count):
            raise ValueError(
                f"Refusing to build graph with {len(evse_nodes):,} EVSE snapshots; "
                f"max_graph_snapshot_count={self.config.max_graph_snapshot_count}. "
                f"grid_mode={grid_mode}, host_power_only={host_power_only}."
            )

        evse_feature_cols = host.feature_columns + power.feature_columns
        evse_node_features_before_fill = evse_nodes[[WINDOW_COL, network.dst_col]].merge(
            env_before_fill, on=WINDOW_COL, how="left"
        )
        evse_node_features = evse_nodes[[WINDOW_COL, network.dst_col]].merge(
            env, on=WINDOW_COL, how="left"
        )
        matched_mask = (
            evse_node_features_before_fill[evse_feature_cols].notna().any(axis=1).to_numpy()
            if evse_feature_cols and len(evse_node_features_before_fill)
            else np.zeros(len(evse_nodes), dtype=bool)
        )
        evse_x = self._scale_dataframe_features(evse_node_features, evse_feature_cols)
        evse_diagnostics = dataframe_feature_diagnostics(
            evse_node_features, evse_feature_cols, evse_x
        )
        if evse_x.shape[1] == 0:
            evse_x = np.zeros((len(evse_nodes), 1), dtype=np.float32)
            evse_feature_cols = ["evse_feature_placeholder"]
            evse_diagnostics = dataframe_feature_diagnostics(
                pd.DataFrame(index=range(len(evse_nodes))), evse_feature_cols, evse_x
            )

        telemetry_rows = int(len(host.frame) + len(power.frame))
        matched_rows = int(matched_mask.sum())
        unmatched_fraction = float(1.0 - matched_rows / max(1, len(evse_nodes)))
        if telemetry_rows == 0:
            feature_source_status = "missing_telemetry_zero_filled"
        elif unmatched_fraction > 0.50:
            feature_source_status = "high_unmatched_telemetry_check_timestamp_join"
        elif evse_x.size and np.count_nonzero(evse_x) == 0:
            feature_source_status = "telemetry_present_all_zero_after_scaling"
        else:
            feature_source_status = "telemetry_matched"
        evse_diagnostics.update(
            {
                "raw_network_rows": int(len(network.frame)),
                "raw_host_rows": int(len(host.frame)),
                "raw_power_rows": int(len(power.frame)),
                "matched_evse_rows_after_timestamp_join": matched_rows,
                "unmatched_fraction": unmatched_fraction,
                "feature_source_status": feature_source_status,
            }
        )

        data["evse"].x = torch.tensor(evse_x, dtype=torch.float32)
        data["evse"].feature_source_status = feature_source_status
        # Preserve actual sampling times independently of zero fill and carry-forward.
        for role, series in (("host", host), ("power", power)):
            observed = evse_nodes[WINDOW_COL].isin(series.frame[WINDOW_COL])
            data["evse"][f"{role}_observed"] = torch.tensor(observed.to_numpy(), dtype=torch.bool)
        evse_window_ids = np.floor(
            evse_nodes[WINDOW_COL].to_numpy(dtype=np.float64) / float(self.config.window_seconds)
        ).astype(np.int64)
        data["evse"].time = torch.tensor(
            evse_nodes[WINDOW_COL].to_numpy(dtype=np.float64), dtype=torch.float64
        )
        data["evse"].window_id = torch.tensor(evse_window_ids, dtype=torch.long)
        data["evse"].window_start_seconds = torch.tensor(
            evse_window_ids.astype(np.float32) * float(self.config.window_seconds),
            dtype=torch.float32,
        )
        data["evse"].network_present_mask = torch.tensor(
            self._make_network_present_mask(evse_nodes, network.frame, network.dst_col),
            dtype=torch.bool,
        )

        dst_categories, dst_codes = np.unique(
            evse_nodes[network.dst_col].astype(str), return_inverse=True
        )
        data["evse"].dst_ip_id = torch.tensor(dst_codes, dtype=torch.long)

        edge_df = network.frame.copy()
        if edge_df.empty:
            ev_ips = np.array([], dtype=object)
            edge_index = np.empty((2, 0), dtype=np.int64)
            edge_attr = np.empty(
                (
                    0,
                    len(network.numeric_feature_columns)
                    + len(network.categorical_feature_columns)
                    + 1,
                ),
                dtype=np.float32,
            )
            edge_y = np.empty((0,), dtype=np.int64)
        else:
            src_codes, ev_ips = pd.factorize(edge_df[network.src_col].astype(str), sort=True)
            evse_index = pd.MultiIndex.from_frame(evse_nodes[[WINDOW_COL, network.dst_col]])
            edge_keys = pd.MultiIndex.from_frame(edge_df[[WINDOW_COL, network.dst_col]])
            evse_codes = evse_index.get_indexer(edge_keys)
            if (evse_codes < 0).any():
                raise RuntimeError("Failed to map some network edges to EVSE snapshot nodes.")

            edge_index = np.vstack([src_codes.astype(np.int64), evse_codes.astype(np.int64)])
            edge_attr = self._make_edge_attr(edge_df, network)
            edge_y = edge_df[EDGE_LABEL_COL].fillna(0).astype("int64").to_numpy()

        data["ev"].x = torch.tensor(self._make_ev_features(len(ev_ips)), dtype=torch.float32)
        data[EDGE_TYPE].edge_index = torch.tensor(edge_index, dtype=torch.long)
        data[EDGE_TYPE].edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
        data[EDGE_TYPE].time = torch.tensor(
            edge_df[WINDOW_COL].to_numpy(dtype=np.float64), dtype=torch.float64
        )

        if self.config.objective in {"edge", "both"}:
            data[EDGE_TYPE].y = torch.tensor(edge_y, dtype=torch.long)
        if self.config.objective in {"node", "both"}:
            data["evse"].y = torch.tensor(
                self._make_node_labels(len(evse_nodes), edge_index, edge_y), dtype=torch.long
            )

        data.parser_metadata = self._make_metadata(
            evse_feature_cols=evse_feature_cols,
            edge_attr_cols=network.numeric_feature_columns
            + network.categorical_feature_columns
            + ["timestamp"],
            ev_ips=ev_ips,
            dst_categories=dst_categories,
            evse_nodes=evse_nodes,
            network=network,
            host=host,
            power=power,
        )
        edge_label_counts = Counter(edge_y.tolist()) if len(edge_y) else Counter()
        node_labels = (
            data["evse"].y.detach().cpu().numpy().tolist() if hasattr(data["evse"], "y") else []
        )
        node_label_counts = Counter(node_labels)
        evse_diagnostics.update(
            {
                "scenario_name": "single_parser_invocation",
                "edge_label_counts": {str(k): int(v) for k, v in edge_label_counts.items()},
                "node_label_counts": {str(k): int(v) for k, v in node_label_counts.items()},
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
            }
        )
        data.parser_metadata["evse_feature_diagnostics"] = evse_diagnostics
        return data

    def _merge_evse_environment(
        self, host: AggregatedTimeSeries, power: AggregatedTimeSeries
    ) -> pd.DataFrame:
        env = pd.merge(host.frame, power.frame, on=WINDOW_COL, how="outer", sort=True)
        if env.empty:
            return pd.DataFrame(columns=[WINDOW_COL] + host.feature_columns + power.feature_columns)

        env = env.sort_values(WINDOW_COL).reset_index(drop=True)
        return defragment_frame(env)

    def _forward_fill_environment_features(
        self, values: pd.DataFrame, times: pd.Series
    ) -> pd.DataFrame:
        """Forward-fill host/power telemetry only; network packet features are never carried forward."""

        cleaned = values.replace([np.inf, -np.inf], np.nan)
        limit_seconds = self.config.max_host_power_carry_forward_seconds
        if limit_seconds is None:
            return cleaned.ffill().fillna(0.0)
        # Observed host windows may be minutes apart even in consecutive rows.
        observed_at = cleaned.notna().mul(times, axis=0).where(cleaned.notna())
        age = observed_at.ffill().rsub(times, axis=0)
        return cleaned.ffill().where(age <= limit_seconds, 0.0).fillna(0.0)

    def _make_evse_nodes(
        self, edge_df: pd.DataFrame, env: pd.DataFrame, dst_col: str
    ) -> pd.DataFrame:
        if not edge_df.empty:
            edge_nodes = edge_df[[WINDOW_COL, dst_col]].drop_duplicates()
        else:
            edge_nodes = pd.DataFrame(columns=[WINDOW_COL, dst_col])

        env_windows = (
            env[[WINDOW_COL]].drop_duplicates()
            if WINDOW_COL in env.columns
            else pd.DataFrame(columns=[WINDOW_COL])
        )
        edge_windows = (
            edge_nodes[[WINDOW_COL]].drop_duplicates()
            if not edge_nodes.empty
            else pd.DataFrame(columns=[WINDOW_COL])
        )
        missing_windows = env_windows[~env_windows[WINDOW_COL].isin(edge_windows[WINDOW_COL])]
        if not missing_windows.empty:
            missing_nodes = missing_windows.copy()
            missing_nodes[dst_col] = EVSE_SENTINEL_DST
            edge_nodes = pd.concat([edge_nodes, missing_nodes], ignore_index=True, sort=False)

        if edge_nodes.empty:
            return pd.DataFrame(columns=[WINDOW_COL, dst_col])

        return (
            edge_nodes.assign(**{dst_col: edge_nodes[dst_col].astype(str)})
            .drop_duplicates()
            .sort_values([WINDOW_COL, dst_col])
            .reset_index(drop=True)
        )

    def _scale_dataframe_features(self, df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
        if self.config.feature_scaling == "minmax":
            return minmax_scale(df, columns)
        if len(df) == 0:
            return np.empty((0, len(columns)), dtype=np.float32)
        if not columns:
            return np.empty((len(df), 0), dtype=np.float32)
        return sanitize_numeric_frame(df, columns).to_numpy(dtype=np.float32)

    def _make_network_present_mask(
        self, evse_nodes: pd.DataFrame, edge_df: pd.DataFrame, dst_col: str
    ) -> np.ndarray:
        if evse_nodes.empty or edge_df.empty:
            return np.zeros(len(evse_nodes), dtype=bool)
        evse_index = pd.MultiIndex.from_frame(evse_nodes[[WINDOW_COL, dst_col]])
        edge_keys = pd.MultiIndex.from_frame(edge_df[[WINDOW_COL, dst_col]].drop_duplicates())
        return np.asarray(evse_index.isin(edge_keys), dtype=bool)

    def _make_edge_attr(self, edge_df: pd.DataFrame, network: AggregatedNetwork) -> np.ndarray:
        numeric = self._scale_dataframe_features(edge_df, network.numeric_feature_columns)
        if network.categorical_feature_columns:
            categorical = sanitize_numeric_frame(
                edge_df, network.categorical_feature_columns
            ).to_numpy(dtype=np.float32)
        else:
            categorical = np.empty((len(edge_df), 0), dtype=np.float32)
        timestamp = self._scale_dataframe_features(edge_df, [WINDOW_COL])
        return np.concatenate([numeric, categorical, timestamp], axis=1).astype(np.float32)

    def _make_ev_features(self, num_ev_nodes: int) -> np.ndarray:
        if self.config.random_ev_features:
            rng = np.random.default_rng(self.config.random_seed)
            return rng.random((num_ev_nodes, self.config.ev_feature_dim), dtype=np.float32)

        features = np.zeros((num_ev_nodes, self.config.ev_feature_dim), dtype=np.float32)
        if num_ev_nodes:
            features[:, 0] = 1.0
        return features

    def _make_node_labels(
        self, num_evse_nodes: int, edge_index: np.ndarray, edge_y: np.ndarray
    ) -> np.ndarray:
        node_y = np.full(num_evse_nodes, self.config.missing_node_label, dtype=np.int64)
        if edge_index.shape[1] == 0:
            return node_y

        labels = pd.DataFrame({"evse_id": edge_index[1], "label": edge_y})
        grouped = labels.groupby("evse_id", sort=False)["label"].max()
        node_y[grouped.index.to_numpy(dtype=np.int64)] = grouped.to_numpy(dtype=np.int64)
        return node_y

    def _make_metadata(
        self,
        evse_feature_cols: Sequence[str],
        edge_attr_cols: Sequence[str],
        ev_ips: np.ndarray,
        dst_categories: np.ndarray,
        evse_nodes: pd.DataFrame,
        network: AggregatedNetwork,
        host: AggregatedTimeSeries,
        power: AggregatedTimeSeries,
    ) -> dict[str, object]:
        metadata: dict[str, object] = {
            "config": asdict(self.config),
            "edge_type": EDGE_TYPE,
            "evse_feature_columns": list(evse_feature_cols),
            "edge_attr_columns": list(edge_attr_cols),
            "network_numeric_feature_columns": network.numeric_feature_columns,
            "network_categorical_feature_columns": network.categorical_feature_columns,
            "host_feature_columns": host.feature_columns,
            "power_feature_columns": power.feature_columns,
            "num_ev_nodes": int(len(ev_ips)),
            "num_evse_nodes": int(len(evse_nodes)),
            "num_edges": int(len(network.frame)),
            "graph_source_type": "host_power_only"
            if network.frame.empty and len(evse_nodes)
            else "network_scenario",
            "label_source": "host_power_only"
            if network.frame.empty and len(evse_nodes)
            else "network_host_power_fusion",
            "window_seconds": float(self.config.window_seconds),
            "window_tag": f"{int(self.config.window_seconds)}s"
            if float(self.config.window_seconds).is_integer()
            else f"{str(self.config.window_seconds).replace('.', 'p')}s",
            "active_class_list": ["Benign", "DoS", "Reconnaissance", "Backdoor", "Cryptojacking"],
            "labels_forward_filled": False,
            "feature_forward_fill_limit_seconds": self.config.max_host_power_carry_forward_seconds,
            "bucket_aggregation": {
                "strategy": "time_bucket",
                "max_complete_window_count": self.config.max_complete_window_count,
                "max_graph_snapshot_count": self.config.max_graph_snapshot_count,
                "use_observed_windows_only_for_host_power_only": self.config.use_observed_windows_only_for_host_power_only,
                "host_power_missing_policy": "forward_fill_then_zero_initial",
                "host_power_max_carry_forward_seconds": self.config.max_host_power_carry_forward_seconds,
                "network_missing_policy": "no communication edge; evse.network_present_mask marks buckets with traffic; packet statistics are never forward-filled",
            },
        }
        if self.config.include_mapping_metadata:
            metadata.update(
                {
                    "ev_ip_to_id": {str(ip): int(idx) for idx, ip in enumerate(ev_ips.tolist())},
                    "evse_dst_ip_to_id": {
                        str(ip): int(idx) for idx, ip in enumerate(dst_categories.tolist())
                    },
                    "evse_node_keys": evse_nodes.to_dict(orient="records"),
                }
            )
        return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse CICEVSE2024 CSVs into one temporal PyG HeteroData graph."
    )
    parser.add_argument(
        "--network",
        nargs="+",
        required=True,
        help="Network traffic CSV files, directories, or glob patterns.",
    )
    parser.add_argument(
        "--host", nargs="*", default=[], help="Host event CSV files, directories, or glob patterns."
    )
    parser.add_argument(
        "--power",
        nargs="*",
        default=[],
        help="Power consumption CSV files, directories, or glob patterns.",
    )
    parser.add_argument("--out", required=True, help="Output .pt path for torch.save(HeteroData).")
    parser.add_argument(
        "--metadata-out", default=None, help="Optional JSON path for parser metadata."
    )
    parser.add_argument(
        "--window-seconds", type=float, default=1.0, help="Temporal bucket size in seconds."
    )
    parser.add_argument("--chunksize", type=int, default=200_000, help="Rows per pandas CSV chunk.")
    parser.add_argument(
        "--objective",
        choices=("edge", "node", "both"),
        default="both",
        help="Where to attach binary targets.",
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
        "--random-ev-features",
        action="store_true",
        help="Use random EV node features instead of static indicators.",
    )
    parser.add_argument("--ev-feature-dim", type=int, default=1, help="EV node feature dimension.")
    parser.add_argument(
        "--include-mapping-metadata",
        action="store_true",
        help="Store IP and EVSE node mappings in HeteroData metadata.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> HeteroData:
    args = parse_args(argv)
    config = CICEVSEParserConfig(
        window_seconds=args.window_seconds,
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

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_heterodata_for_export(data)
    torch.save(data, out_path)

    if args.metadata_out:
        metadata_path = Path(args.metadata_out).expanduser()
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(data.parser_metadata, indent=2), encoding="utf-8")

    print(
        "Saved HeteroData to "
        f"{out_path} | ev nodes={data['ev'].num_nodes}, "
        f"evse nodes={data['evse'].num_nodes}, edges={data[EDGE_TYPE].num_edges}"
    )
    return data


if __name__ == "__main__":
    main()
