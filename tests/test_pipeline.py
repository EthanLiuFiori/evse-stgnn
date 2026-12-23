import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch, HeteroData

from cicevse_parser import CICEVSEHeteroGraphParser
from cicevse_parser.build_scenario_graphs import (
    NetworkFeatureSchema,
    _add_canonical_attack_column,
    _ensure_communication_schema,
)
from evse_stgnn.data import (
    FORWARD,
    REVERSE,
    STEPS,
    Window,
    fit_scalers,
    load_graph,
    network_split,
    sequence_graph,
    windows_for,
)
from evse_stgnn.demo import example_graph
from evse_stgnn.models import MODELS, build_model
from evse_stgnn.train import metrics


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    torch.set_num_threads(2)
    g = example_graph(tmp_path_factory.mktemp("sample"))
    g["evse"].final_multiclass_label = torch.zeros(len(g["evse"].x), dtype=torch.long)
    g.parser_metadata.update(
        graph_source_type="host_power_only",
        time_alignment_diagnostics={"host_duration_seconds": 700, "power_duration_seconds": 895},
    )
    return g


def test_timestamp_removed_without_erasing_data():
    g = HeteroData()
    g[FORWARD].edge_index = torch.tensor([[0], [0]])
    g[FORWARD].edge_attr = torch.tensor([[7.0, 10.0]])
    g.parser_metadata = {"edge_attr_columns": ["packets", "timestamp"]}
    _ensure_communication_schema(g, NetworkFeatureSchema(["packets"], [], []))
    assert g[FORWARD].edge_attr.tolist() == [[7.0]]
    with pytest.raises(ValueError, match="feature order"):
        _ensure_communication_schema(g, NetworkFeatureSchema(["unexpected"], [], []))


def test_elapsed_carry_forward():
    parser = CICEVSEHeteroGraphParser()
    values = pd.DataFrame({"power": [4.0, None, None]})
    actual = parser._forward_fill_environment_features(values, pd.Series([0.0, 10.0, 60.0]))
    assert actual.power.tolist() == [4.0, 4.0, 0.0]


def test_unknown_labels_fail_closed():
    with pytest.raises(ValueError, match="Unknown labels"):
        _add_canonical_attack_column(pd.DataFrame({"attack": ["unrecognized"]}), "sample")


def test_priority_and_purged_splits(graph):
    g = graph.clone()
    g["evse"].final_multiclass_label[:3] = torch.tensor([1, 3, 4])
    rows = windows_for("record", g)
    assert rows[0].label == 3
    for left, right in (("train", "val"), ("val", "test")):
        end = max(w.stop for w in rows if w.split == left)
        start = min(w.start for w in rows if w.split == right)
        assert start - end >= STEPS
    common = windows_for("record", g, coverage="common")
    assert max(w.stop for w in common) == 141
    assert len(common) < len(rows)


def test_network_variants_stay_together():
    assert network_split("syn-stealth") == network_split("syn-stealth-scan")
    assert network_split("service-detection") == network_split("service-detection-scan")
    with pytest.raises(ValueError):
        network_split("new_family")


def test_scaling_ignores_overlap_and_holdout(graph):
    rows = [Window("g", i, split, 0, 60) for i, split in ((0, "train"), (2, "train"), (80, "test"))]
    g = graph.clone()
    g["evse"].x[80:] = 1e6
    g[FORWARD].edge_attr[160:] = 1e6
    stats = fit_scalers({"g": g}, rows)
    torch.testing.assert_close(stats["node_mean"], g["evse"].x[:14].mean(0))
    torch.testing.assert_close(stats["edge_mean"], g[FORWARD].edge_attr[:28].mean(0))


def test_round_trip_and_step_isolation(graph, tmp_path):
    path = tmp_path / "graph.pt"
    torch.save(graph, path)
    g = sequence_graph(load_graph(path), 4, None)
    src, dst = g[FORWARD].edge_index
    assert torch.equal(g["ev"].step[src], g["evse"].step[dst])
    assert torch.equal(g[REVERSE].edge_index, g[FORWARD].edge_index.flip(0))
    assert "final_multiclass_label" not in g["evse"]
    with pytest.raises(ValueError, match="Incomplete"):
        sequence_graph(graph, 179, None)


@pytest.mark.parametrize("name", MODELS)
def test_forward_backward_and_empty_step_invariance(name, graph):
    model = build_model(name, 3, 1, hidden=8)
    full = sequence_graph(graph, 0, None)
    empty = full.clone()
    for edge in (FORWARD, REVERSE):
        empty[edge].edge_attr = empty[edge].edge_attr[:0]
        empty[edge].edge_index = empty[edge].edge_index[:, :0]
    mixed = Batch.from_data_list([empty, full])
    logits = model(mixed)
    assert logits.shape == (2, 5)
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    torch.testing.assert_close(
        model(Batch.from_data_list([empty]))[0], model(mixed)[0], atol=1e-5, rtol=1e-5
    )
    if name == "gatv2":
        weights = model.extract_attention(mixed)[FORWARD]
        torch.testing.assert_close(weights.reshape(-1, 2).sum(1), torch.ones(STEPS))


def test_missing_predictions_are_scored():
    result = metrics(torch.arange(5), torch.tensor([3, 1, 2, 3, 4]))
    assert result["per_class"]["Benign"]["recall"] == 0
    assert result["confusion_matrix"][0][3] == 1
    assert result["macro_f1"] < result["accuracy"]
