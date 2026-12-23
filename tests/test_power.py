"""Regression checks for the optional power decision and reported paired comparison."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evse_stgnn.data import FORWARD, Window
from evse_stgnn.demo import power_example
from evse_stgnn.power import PowerFallback, apply_votes, passes_validation, power_vector
from evse_stgnn.train import metrics


def test_observations_and_missing_channels():
    graph = power_example()
    station = graph["evse"]
    station.power_observed[1:] = False
    station.x[1:] = 999
    np.testing.assert_equal(power_vector(graph, 0), station.x[0].numpy())
    station.host_observed[-1] = True
    assert power_vector(graph, 0) is None
    station.host_observed[-1] = False
    station.power_observed[0] = False
    assert power_vector(graph, 0) is None
    station.power_observed[0] = True
    station.x[0] = 0
    assert power_vector(graph, 0) is None
    del station.power_observed
    with pytest.raises(ValueError, match="Rebuild"):
        power_vector(graph, 0)


def test_traffic_prevents_override():
    graph = power_example()
    graph[FORWARD].edge_index = torch.tensor([[0], [0]])
    graph[FORWARD].edge_attr = torch.ones(1, 1)
    assert power_vector(graph, 0) is None


def test_training_only_and_checkpoint(tmp_path):
    records, windows = {}, []
    for i in range(6):
        graph = power_example()
        graph.parser_metadata["graph_source_type"] = "host_power_only"
        graph["evse"].x *= i + 1
        graph["evse"].host_observed.fill_(True)
        records[str(i)] = graph
        windows.append(Window(str(i), 0, "train", 0 if i < 5 else 3, 60))
    windows.extend(
        [windows[0], Window("absent", 0, "val", 1, 60), Window("absent", 0, "test", 2, 60)]
    )
    rule = PowerFallback.fit(records, windows)
    assert len(rule.labels) == 6
    path = tmp_path / "power.pt"
    torch.save(rule.state(), path)
    restored = PowerFallback(**torch.load(path, weights_only=True))
    assert restored.votes(power_example(), 0) == 5
    assert restored.votes(records["0"], 0) == -1


def test_unanimity_and_validation():
    base = torch.tensor([3, 2, 1, 4])
    assert apply_votes(base, torch.tensor([-1, 0, 4, 5])).tolist() == [3, 2, 1, 0]
    report = dict(
        eligible={"Benign": 2, "Backdoor": 1}, benign_recovered=1, attack_predictions_changed=0
    )
    assert passes_validation(report)
    assert not passes_validation({**report, "attack_predictions_changed": 1})
    assert not passes_validation({**report, "benign_recovered": 0})
    assert not passes_validation({**report, "eligible": {"Benign": 2}})


def test_paired_results():
    docs = Path(__file__).resolve().parents[1] / "docs"
    previous = {
        row["run"]["seed"]: row
        for row in json.loads((docs / "benchmark.json").read_text())
        if row["run"]["model"] == "gatv2" and row["run"]["coverage"] == "observed"
    }
    paired = json.loads((docs / "paired.json").read_text())
    assert [r["run"]["seed"] for r in paired] == [42, 43, 44]
    for row in paired:
        assert row["confusion_matrix"] == previous[row["run"]["seed"]]["confusion_matrix"]
        rule = row["power_fallback"]
        assert passes_validation(rule["validation"])
        assert rule["test"]["attack_predictions_changed"] == 0
        expected = torch.tensor(row["confusion_matrix"])
        expected[0] = torch.tensor([47, 0, 0, 19, 0])
        labels, predicted = (
            torch.cartesian_prod(torch.arange(5), torch.arange(5))
            .repeat_interleave(expected.flatten(), dim=0)
            .T
        )
        assert metrics(labels, predicted) == rule["metrics"]
