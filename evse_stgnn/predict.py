"""Inspect one sequence using a checkpoint from this release."""

import argparse
from pathlib import Path

import torch
from torch_geometric.data import Batch

from .data import CLASSES, FORWARD, load_graph, sequence_graph
from .models import SpatialTemporalHeteroGATv2, build_model
from .power import K, PowerFallback, apply_votes


class CheckpointPredictor:
    """Keep a fitted model and its optional fallback in memory for repeated inference."""

    def __init__(self, checkpoint: Path):
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.saved = saved
        self.model = build_model(**saved["config"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.fallback = PowerFallback(**saved["power"]) if "power" in saved else None

    @torch.inference_mode()
    def infer(self, graph, start: int) -> tuple[dict[str, float], str, int]:
        meta = graph.parser_metadata
        if (
            meta.get("final_feature_scaling") != "deferred_to_training_split"
            or meta["window_seconds"] != 5
            or self.saved["classes"] != CLASSES
            or self.saved["node_features"] != meta["evse_feature_columns"]
            or self.saved["edge_features"] != meta["edge_attr_columns"]
        ):
            raise ValueError("Graph and checkpoint have different preprocessing or feature schemas")
        batch = Batch.from_data_list([sequence_graph(graph, start, self.saved["scalers"])])
        scores = self.model(batch)[0].softmax(dim=0)
        if not scores.isfinite().all():
            raise ValueError("Non-finite scores")
        if isinstance(self.model, SpatialTemporalHeteroGATv2):
            weights = self.model.extract_attention(batch)[FORWARD]
            if len(weights):
                print(
                    f"Incoming edges: {len(weights)}. Largest mean attention weight: {weights.max():.3f}"
                )
            else:
                print("This sequence has no communication edges.")
        votes = self.fallback.votes(graph, start) if self.fallback is not None else -1
        decision = apply_votes(scores.argmax(), torch.tensor(votes))
        return dict(zip(CLASSES, scores.tolist(), strict=True)), CLASSES[decision.item()], votes


def infer(checkpoint: Path, graph_path: Path, start: int) -> tuple[dict[str, float], str, int]:
    return CheckpointPredictor(checkpoint).infer(load_graph(graph_path), start)


def classify(checkpoint: Path, graph_path: Path, start: int) -> dict[str, float]:
    """Return the base scores. Use infer() for the checkpoint's final decision."""
    return infer(checkpoint, graph_path, start)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--start", type=int, default=0, help="Zero-based observation index")
    args = parser.parse_args()
    torch.set_num_threads(2)
    results, label, votes = infer(args.checkpoint, args.graph, args.start)
    print("Base model scores")
    for name, score in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"{name:20} {score:.5f}")
    if votes >= 0:
        print(f"Power neighbors voting benign: {votes}/{K}")
    print(f"Final prediction: {label}")


if __name__ == "__main__":
    main()
