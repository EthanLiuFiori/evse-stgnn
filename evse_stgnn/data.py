"""Build disconnected snapshot batches from the five-second EVSE-B exports."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.data.feature_store import TensorAttr
from torch_geometric.data.graph_store import EdgeAttr
from torch_geometric.data.storage import BaseStorage, EdgeStorage, NodeStorage

from cicevse_parser import CANONICAL_CLASS_NAMES, CANONICAL_CLASS_TO_ID
from cicevse_parser.cicevse_to_heterodata import EDGE_TYPE, reverse_edge_type

CLASSES = tuple(CANONICAL_CLASS_NAMES)
FORWARD = EDGE_TYPE
REVERSE = reverse_edge_type(FORWARD)
STEPS = 12
STRIDE = 2
SPLITS = ("train", "val", "test")
PRIORITY = (3, 4, 1, 2, 0)

# Hold out entire network techniques, including their different operating states.
FAMILIES = {
    "train": {
        "aggressive_scan",
        "icmp_flood",
        "icmp_fragmentation",
        "os_fingerprinting",
        "port_scan",
        "push_ack_flood",
        "syn_stealth",
        "synonymous_ip_flood",
    },
    "val": {"syn_flood", "vulnerability_scan"},
    "test": {"tcp_flood", "udp_flood", "service_detection"},
}


@dataclass(frozen=True)
class Window:
    record: str
    start: int
    split: str
    label: int
    duration_s: int

    @property
    def stop(self) -> int:
        return self.start + STEPS


def network_split(scenario: str) -> str:
    family = scenario.lower().replace("-", "_")
    family = {"service_detection_scan": "service_detection", "syn_stealth_scan": "syn_stealth"}.get(
        family, family
    )
    for split, families in FAMILIES.items():
        if family in families:
            return split
    raise ValueError(f"No split assigned for network scenario {scenario!r}")


def temporal_split(start: int, count: int) -> str | None:
    """Separate adjacent splits by at least one full context of unused observations."""
    first, second = int(0.65 * count), int(0.80 * count)
    if start + STEPS <= first - STEPS:
        return "train"
    if first <= start and start + STEPS <= second:
        return "val"
    if start >= second + STEPS:
        return "test"
    return None


def load_graph(path: Path) -> HeteroData:
    """Read a local parser export with only the PyG storage types allowlisted."""
    with torch.serialization.safe_globals(
        [HeteroData, NodeStorage, EdgeStorage, BaseStorage, TensorAttr, EdgeAttr]
    ):
        graph = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(graph, HeteroData):
        raise ValueError(f"Unexpected graph format in {path.name}")
    graph.validate(raise_on_error=True)
    return graph


def load_records(folder: Path) -> dict[str, HeteroData]:
    paths = sorted(folder.glob("*_5s.pt"))
    if len(paths) != 37:
        raise ValueError(f"Expected 37 scenario graphs in {folder}, found {len(paths)}")
    records = {}
    schema = None
    for path in paths:
        graph = load_graph(path)
        metadata = graph.parser_metadata
        if metadata.get("final_feature_scaling") != "deferred_to_training_split":
            raise ValueError(f"Rebuild {path.name} with this release's parser before training")
        if (
            metadata["window_seconds"] != 5
            or metadata["canonical_class_mapping"] != CANONICAL_CLASS_TO_ID
        ):
            raise ValueError(f"Unexpected time resolution or label mapping in {path.name}")
        current = (metadata["evse_feature_columns"], metadata["edge_attr_columns"])
        if schema is not None and schema != current:
            raise ValueError(f"Feature order changed in {path.name}")
        schema = current
        for features, names in zip(
            (graph["evse"].x, graph[FORWARD].edge_attr), schema, strict=True
        ):
            if features.shape[1] != len(names) or not torch.isfinite(features).all():
                raise ValueError(f"Invalid features in {path.name}")
        if (
            metadata["graph_source_type"] == "network_scenario"
            and not graph[FORWARD].edge_attr.any()
        ):
            raise ValueError(f"All network attributes are zero in {path.name}")
        records[path.stem] = graph
    return records


def windows_for(name: str, graph: HeteroData, *, coverage: str = "observed") -> list[Window]:
    station = graph["evse"]
    times, sizes = station.window_id.unique_consecutive(return_counts=True)
    if len(times) < STEPS or (times.diff() <= 0).any():
        raise ValueError(f"Insufficient or unordered observations in {name}")
    labels = station.final_multiclass_label
    if labels.min() < 0 or labels.max() >= len(CLASSES):
        raise ValueError(f"Invalid class ID in {name}")
    offsets = [0, *sizes.cumsum(0).tolist()]
    source = graph.parser_metadata["graph_source_type"]
    if source not in {"network_scenario", "host_power_only"}:
        raise ValueError(f"Unexpected capture source in {name}")
    if coverage == "common" and source == "host_power_only":
        # A minute-resolution power log may continue long after the host recording.
        timing = graph.parser_metadata["time_alignment_diagnostics"]
        horizon = min(timing["host_duration_seconds"], timing["power_duration_seconds"])
        times = times[times * 5 <= horizon]
        if len(times) < STEPS:
            raise ValueError(f"Insufficient shared duration in {name}")
    fixed = (
        network_split(graph.parser_metadata["scenario"]) if source == "network_scenario" else None
    )
    starts = list(range(0, len(times) - STEPS + 1, STRIDE))
    if starts[-1] + STEPS < len(times):
        starts.append(len(times) - STEPS)
    result = []
    for start in starts:
        split = fixed or temporal_split(start, len(times))
        if split is None:
            continue
        stop = start + STEPS
        present = set(labels[offsets[start] : offsets[stop]].tolist())
        label = next(i for i in PRIORITY if i in present)
        duration = 5 * (int(times[stop - 1] - times[start]) + 1)
        result.append(Window(name, start, split, label, duration))
    return result


def fit_scalers(records: dict[str, HeteroData], windows: Iterable[Window]) -> dict[str, Tensor]:
    """Count each training node and forward edge once, even in overlapping sequences."""
    masks = {
        name: torch.zeros(len(g["evse"].window_id.unique()), dtype=torch.bool)
        for name, g in records.items()
    }
    for row in windows:
        if row.split == "train":
            masks[row.record][row.start : row.stop] = True
    nodes, edges = [], []
    for name, g in records.items():
        _, inverse = g["evse"].window_id.unique_consecutive(return_inverse=True)
        keep = masks[name][inverse]
        nodes.append(g["evse"].x[keep])
        edge_keep = keep[g[FORWARD].edge_index[1]]
        edges.append(g[FORWARD].edge_attr[edge_keep])
    stats = {}
    for kind, blocks in (("node", nodes), ("edge", edges)):
        values = torch.cat(blocks).double()
        if not len(values):
            raise ValueError(f"No training rows for {kind} scaling")
        std, mean = torch.std_mean(values, dim=0, correction=0)
        stats[kind + "_mean"] = mean.float()
        stats[kind + "_scale"] = torch.where(std > 0, std, 1.0).float()
    return stats


def sequence_graph(
    graph: HeteroData, start: int, stats: dict[str, Tensor] | None, *, all_sources: bool = False
) -> HeteroData:
    """Relabel clients per time step so messages cannot cross snapshots.

    The diagnostic replay of old checkpoints uses the original all-source pool.
    New experiments only include clients observed in the current time bucket.
    """
    station = graph["evse"]
    flow = graph[FORWARD]
    _, step = station.window_id.unique_consecutive(return_inverse=True)
    step = step - start
    mask = (step >= 0) & (step < STEPS)
    if not len(step) or start < 0 or step[-1] < STEPS - 1:
        raise ValueError("Incomplete sequence")
    out = HeteroData()
    x = station.x[mask]
    out["evse"].step = step[mask]
    for key in ("host_observed", "power_observed"):
        if key in station:
            out["evse"][key] = station[key][mask]
    src, dst = flow.edge_index[:, mask[flow.edge_index[1]]]
    attrs = flow.edge_attr[mask[flow.edge_index[1]]]
    if stats is not None:
        x = (x - stats["node_mean"]) / stats["node_scale"]
        attrs = (attrs - stats["edge_mean"]) / stats["edge_scale"]
    out["evse"].x = x
    clients = graph["ev"].x
    if not len(clients):
        clients = clients.new_zeros((1, clients.shape[1]))
    # One inactive placeholder in an empty window keeps pooling defined.
    width = len(clients)
    keys = step[dst] * width + src
    slots = torch.arange(STEPS)
    if all_sources:
        chosen = torch.arange(STEPS * width)
        client_x = clients.repeat(STEPS, 1)
    else:
        empty = torch.bincount(step[dst], minlength=STEPS) == 0
        chosen = torch.cat([keys, slots[empty] * width]).unique(sorted=True)
        client_x = clients[chosen % width].clone()
        client_x[empty[chosen // width]] = 0
    out["ev"].x = client_x
    out["ev"].step = chosen // width
    edge_index = torch.stack([torch.searchsorted(chosen, keys), dst - mask.nonzero()[0, 0]])
    out[FORWARD].edge_index = edge_index
    out[REVERSE].edge_index = edge_index.flip(0)
    out[FORWARD].edge_attr = attrs
    out[REVERSE].edge_attr = attrs
    return out
