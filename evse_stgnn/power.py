"""Optional power-only decision rule for offline experiments with missing telemetry."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch_geometric.data import HeteroData

from .data import CLASSES, FORWARD, Window, sequence_graph

K = 5
BENIGN = CLASSES.index("Benign")
POWER = ("shunt_voltage", "bus_voltage_v", "current_ma", "power_mw")


def power_vector(graph: HeteroData, start: int, *, training: bool = False) -> np.ndarray | None:
    """Read raw, observed power rows. Inference never consults a scenario or target."""
    names = graph.parser_metadata["evse_feature_columns"]
    if not all(name in names for name in POWER):
        raise ValueError("The power experiment requires the four EVSE-B power channels")
    seq = sequence_graph(graph, start, None)
    station = seq["evse"]
    for flag in ("host_observed", "power_observed"):
        if (
            flag not in station
            or station[flag].dtype != torch.bool
            or station[flag].shape != (len(station.x),)
        ):
            raise ValueError("Rebuild graphs with the sensor-aware parser for observation masks")
    if seq[FORWARD].num_edges or (not training and station.host_observed.any()):
        return None
    samples = station.x[station.power_observed][:, [names.index(name) for name in POWER]]
    if not len(samples) or not samples.isfinite().all() or not samples.any():
        return None
    return np.median(samples.numpy(), axis=0)


class PowerFallback:
    """Keep only training examples in the checkpoint, rebuilding the small index on load."""

    def __init__(self, vectors: Tensor, labels: Tensor):
        if vectors.shape != (len(labels), len(POWER)) or len(labels) < K:
            raise ValueError("Insufficient or incompatible power examples")
        if not (labels == BENIGN).any() or not (labels != BENIGN).any():
            raise ValueError("Power examples need both benign and attack labels")
        self.vectors = vectors
        self.labels = labels
        self.index = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
        self.index.fit(vectors.numpy(), labels.numpy())

    @classmethod
    def fit(cls, records: dict[str, HeteroData], windows: Iterable[Window]):
        unique = {}
        for row in windows:
            if row.split != "train":
                continue
            graph = records[row.record]
            if graph.parser_metadata["graph_source_type"] != "host_power_only":
                continue
            vector = power_vector(graph, row.start, training=True)
            if vector is not None:
                # Repeated overlapping windows can yield identical measurements.
                unique[(row.label, *vector)] = vector
        if not unique:
            raise ValueError("No usable power observations in training")
        return cls(
            torch.from_numpy(np.stack(list(unique.values()))),
            torch.tensor([key[0] for key in unique]),
        )

    def state(self) -> dict[str, Tensor]:
        return {"vectors": self.vectors, "labels": self.labels}

    def votes(self, graph: HeteroData, start: int) -> int:
        vector = power_vector(graph, start)
        if vector is None:
            return -1
        probabilities = self.index.predict_proba(vector[None, :])[0]
        return round(float(probabilities[list(self.index.classes_).index(BENIGN)]) * K)


@dataclass(frozen=True)
class Decisions:
    predictions: Tensor
    votes: Tensor


def apply_votes(base: Tensor, votes: Tensor) -> Tensor:
    if votes.shape != base.shape or not ((votes >= -1) & (votes <= K)).all():
        raise ValueError("Expected one vote count per prediction")
    return torch.where(votes == K, BENIGN, base)


def decide(
    fallback: PowerFallback, records: dict[str, HeteroData], rows: list[Window], base: Tensor
) -> Decisions:
    votes = torch.tensor([fallback.votes(records[w.record], w.start) for w in rows])
    return Decisions(apply_votes(base, votes), votes)


def audit(truth: Tensor, base: Tensor, decisions: Decisions) -> dict:
    eligible = decisions.votes >= 0
    changed = base != decisions.predictions
    benign = truth == BENIGN
    return {
        "eligible": {name: int((eligible & (truth == i)).sum()) for i, name in enumerate(CLASSES)},
        "benign_recovered": int((changed & benign).sum()),
        "attack_predictions_changed": int((changed & ~benign).sum()),
        "false_alarms": int((benign & (decisions.predictions != BENIGN)).sum()),
        "missed_attacks": int((~benign & (decisions.predictions == BENIGN)).sum()),
    }


def passes_validation(report: dict) -> bool:
    attacks = sum(count for name, count in report["eligible"].items() if name != "Benign")
    return (
        attacks > 0 and report["benign_recovered"] > 0 and report["attack_predictions_changed"] == 0
    )
