import json
from pathlib import Path

import pytest
import torch

from evse_stgnn.data import CLASSES
from evse_stgnn.report import summarize
from evse_stgnn.train import metrics

SUMMARY = Path(__file__).resolve().parents[1] / "docs" / "benchmark.json"


def test_published_results_are_consistent():
    runs = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert len(runs) == 24 and len(summarize(SUMMARY)) == 8
    for result in runs:
        assert tuple(result["class_order"]) == CLASSES
        matrix = torch.tensor(result["confusion_matrix"])
        expected = (
            [66, 94, 87, 226, 43]
            if result["run"]["coverage"] == "observed"
            else [46, 94, 87, 209, 27]
        )
        assert matrix.sum(1).tolist() == expected
        actual, predicted = (
            torch.cartesian_prod(torch.arange(5), torch.arange(5))
            .repeat_interleave(matrix.flatten(), dim=0)
            .T
        )
        calculated = metrics(actual, predicted)
        for key in ("macro_f1", "accuracy", "balanced_accuracy"):
            assert calculated[key] == pytest.approx(result[key])
        for label in CLASSES:
            assert calculated["per_class"][label] == pytest.approx(result["per_class"][label])
