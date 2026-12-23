"""A small CPU demonstration using synthetic sensor readings and local CSVs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, HeteroData
from torch_geometric.loader import DataLoader

from cicevse_parser import CICEVSEHeteroGraphParser, CICEVSEParserConfig
from cicevse_parser.build_scenario_graphs import NetworkFeatureSchema, _ensure_communication_schema

from .data import CLASSES, FORWARD, STEPS, Window, fit_scalers, sequence_graph
from .models import build_model
from .power import POWER, PowerFallback, apply_votes
from .train import predict, train_epoch


def example_graph(folder: Path):
    """Create five toy patterns with three variations each. No traffic is sent."""
    rng = np.random.default_rng(42)
    patterns = np.array([[2, 1, 5], [5, 4, 8], [2, 6, 5], [6, 2, 5], [8, 3, 9]])
    n = len(patterns) * 3 * STEPS
    t = np.arange(n) * 5
    values = np.tile(patterns, (3, 1)).repeat(STEPS, axis=0) + rng.normal(0, 0.25, (n, 3))
    host = pd.DataFrame({"time": t, "instructions": values[:, 0], "cache_misses": values[:, 1]})
    power = pd.DataFrame({"time": t, "power_mw": values[:, 2]})
    network = pd.DataFrame(
        {
            "requested_timestamp": t.repeat(2),
            "dst_ip": "192.0.2.10",
            "src_ip": ["192.0.2.1", "192.0.2.2"] * n,
            "packets": rng.integers(1, 100, 2 * n),
        }
    )
    paths = [folder / f"{name}.csv" for name in ("network", "host", "power")]
    for table, path in zip((network, host, power), paths, strict=True):
        table.to_csv(path, index=False)
    parser = CICEVSEHeteroGraphParser(
        CICEVSEParserConfig(
            window_seconds=5,
            feature_scaling="none",
            network_feature_columns=["packets"],
            network_categorical_columns=[],
            host_feature_columns=["instructions", "cache_misses"],
            power_feature_columns=["power_mw"],
        )
    )
    graph = parser.parse(*[[str(path)] for path in paths])
    _ensure_communication_schema(graph, NetworkFeatureSchema(["packets"], [], []))
    return graph


def power_example() -> HeteroData:
    """A synthetic station with power samples and no host or traffic readings."""
    graph = HeteroData()
    graph.parser_metadata = {"evse_feature_columns": list(POWER)}
    graph["ev"].x = torch.zeros(1, 1)
    graph["evse"].window_id = torch.arange(STEPS)
    graph["evse"].x = torch.tensor([[1.0, 12.0, 100.0, 1200.0]]).repeat(STEPS, 1)
    graph["evse"].host_observed = torch.zeros(STEPS, dtype=torch.bool)
    graph["evse"].power_observed = torch.ones(STEPS, dtype=torch.bool)
    graph[FORWARD].edge_index = torch.empty(2, 0, dtype=torch.long)
    graph[FORWARD].edge_attr = torch.empty(0, 1)
    return graph


def show_fallback() -> None:
    graph = power_example()
    factors = torch.tensor([0.98, 0.99, 1.0, 1.01, 1.02, 2.0])
    reference = factors[:, None] * graph["evse"].x[0]
    rule = PowerFallback(reference, torch.tensor([0, 0, 0, 0, 0, 3]))
    print("Separate synthetic example with an assumed Backdoor prediction:")
    for present in (False, True):
        graph["evse"].host_observed.fill_(present)
        votes = rule.votes(graph, 0)
        final = apply_votes(torch.tensor(3), torch.tensor(votes))
        reason = "fallback skipped" if votes < 0 else f"{votes} benign votes"
        print(f"  Host present: {present!s:5}  {reason:18}  Final: {CLASSES[final.item()]}")


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(2)
    print("Synthetic pipeline demo. The five patterns are invented for this example.")
    with TemporaryDirectory() as tmp:
        graph = example_graph(Path(tmp))
    print(f"{len(graph['evse'].x)} time steps, {graph[FORWARD].num_edges} communication edges")
    windows = [
        Window("example", i * STEPS, "train" if i < 10 else "demo", i % 5, 60) for i in range(15)
    ]
    stats = fit_scalers({"example": graph}, windows)
    examples = []
    for window in windows:
        example = sequence_graph(graph, window.start, stats)
        example.y = torch.tensor([window.label])
        examples.append(example)
    model = build_model("gatv2", 3, 1, hidden=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loader = DataLoader(examples[:10], batch_size=10)
    for epoch in range(1, 31):
        loss = train_epoch(model, loader, optimizer, torch.ones(5), "cpu")
        if epoch in (1, 10, 20, 30):
            print(f"Epoch {epoch:2d}   training loss {loss:.4f}")
    truth, logits = predict(model, DataLoader(examples[10:], batch_size=5), "cpu")
    print("Pattern             Model prediction")
    for actual, predicted in zip(truth, logits.argmax(1), strict=True):
        print(f"{CLASSES[actual]:20s}{CLASSES[predicted]}")
    weights = model.extract_attention(Batch.from_data_list([examples[-1]]))[FORWARD]
    print(
        "First step, attention on the two incoming edges:",
        [round(float(v), 3) for v in weights[:2]],
    )
    show_fallback()
    print("For the CICEVSE2024 measurements, see docs/results.md.")


if __name__ == "__main__":
    main()
