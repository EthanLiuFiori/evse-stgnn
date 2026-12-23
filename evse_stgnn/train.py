"""Train, select by validation macro F1, and evaluate a fixed split once."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from .data import (
    CLASSES,
    SPLITS,
    STEPS,
    STRIDE,
    fit_scalers,
    load_records,
    sequence_graph,
    windows_for,
)
from .models import MODELS, SpatialTemporalHeteroGATv2, build_model
from .power import PowerFallback, audit, decide, passes_validation


def metrics(truth: Tensor, predicted: Tensor) -> dict:
    labels = list(range(len(CLASSES)))
    report = classification_report(
        truth.cpu(),
        predicted.cpu(),
        labels=labels,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float((truth == predicted).double().mean()),
        "macro_f1": report["macro avg"]["f1-score"],
        "balanced_accuracy": report["macro avg"]["recall"],
        "per_class": {name: report[name] for name in CLASSES},
        "confusion_matrix": confusion_matrix(truth.cpu(), predicted.cpu(), labels=labels).tolist(),
    }


def train_epoch(
    model: nn.Module, loader: DataLoader, optimizer, weights: Tensor, device: str
) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        if isinstance(model, SpatialTemporalHeteroGATv2):
            logits, anomaly = model(batch, auxiliary=True)
            loss = F.cross_entropy(logits, batch.y, weight=weights)
            loss += 0.25 * F.binary_cross_entropy_with_logits(anomaly, (batch.y != 0).float())
        else:
            loss = F.cross_entropy(model(batch), batch.y, weight=weights)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * batch.num_graphs
    return total / len(loader.dataset)


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[Tensor, Tensor]:
    model.eval()
    actual, scores = [], []
    for batch in loader:
        batch = batch.to(device)
        actual.append(batch.y.cpu())
        scores.append(model(batch).cpu())
    logits = torch.cat(scores)
    if not logits.isfinite().all():
        raise ValueError("Non-finite model predictions")
    return torch.cat(actual), logits


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.output.exists():
        raise FileExistsError(f"Choose a new run folder: {args.output}")
    records = load_records(args.graphs)
    rows = [w for name, g in records.items() for w in windows_for(name, g, coverage=args.coverage)]
    stats = fit_scalers(records, rows)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(asdict(row) for row in rows)
    table.to_csv(output / "split.csv", index=False)
    datasets = {split: [] for split in SPLITS}
    for row in rows:
        g = sequence_graph(records[row.record], row.start, stats)
        g.y = torch.tensor([row.label])
        datasets[row.split].append(g)
    loaders = {}
    for split, dataset in datasets.items():
        counts = torch.bincount(
            torch.tensor([g.y.item() for g in dataset], dtype=torch.long), minlength=len(CLASSES)
        )
        print(split, counts.tolist(), flush=True)
        if counts.min() == 0:
            raise ValueError(f"Missing class in {split}")
        if split == "train":
            weights = counts.float().reciprocal()
            weights = (weights / weights.mean()).to(args.device)
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train")
    features = next(iter(records.values())).parser_metadata
    config = {
        "name": args.model,
        "node_width": len(features["evse_feature_columns"]),
        "edge_width": len(features["edge_attr_columns"]),
        "hidden": args.hidden,
    }
    model = build_model(**config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    best, best_epoch = -1.0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, weights, args.device)
        truth, logits = predict(model, loaders["val"], args.device)
        val_loss = F.cross_entropy(logits, truth).item()
        score = metrics(truth, logits.argmax(1))["macro_f1"]
        history.append(dict(epoch=epoch, train_loss=loss, val_loss=val_loss, val_macro_f1=score))
        print(f"Epoch {epoch:02d}   loss {loss:.4f}   validation macro F1 {score:.4f}", flush=True)
        scheduler.step(val_loss)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "scalers": stats,
                    "classes": CLASSES,
                    "node_features": features["evse_feature_columns"],
                    "edge_features": features["edge_attr_columns"],
                    "epoch": epoch,
                },
                output / "best.pt",
            )
        elif epoch - best_epoch >= args.patience:
            break
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    fallback = None
    if args.power_fallback:
        fallback = PowerFallback.fit(records, rows)
        val_truth, val_scores = predict(model, loaders["val"], args.device)
        val_base = val_scores.argmax(1)
        val_decisions = decide(fallback, records, [w for w in rows if w.split == "val"], val_base)
        validation = audit(val_truth, val_base, val_decisions)
        print("Power validation", validation, flush=True)
        if not passes_validation(validation):
            raise ValueError("Power rule failed validation. Only the base checkpoint was saved.")
        torch.save({**checkpoint, "power": fallback.state()}, output / "hybrid.pt")
    truth, logits = predict(model, loaders["test"], args.device)
    result = metrics(truth, logits.argmax(1))
    run_config = {k: v for k, v in vars(args).items() if k not in {"graphs", "output"}}
    result.update(
        {
            "run": run_config,
            "steps": STEPS,
            "stride": STRIDE,
            "best_epoch": best_epoch,
            "validation_macro_f1": best,
            "class_order": CLASSES,
        }
    )
    predictions = table[table.split == "test"].copy()
    predictions["predicted"] = logits.argmax(1).numpy()
    predictions[list(CLASSES)] = logits.softmax(1).numpy()
    if fallback is not None:
        base = logits.argmax(1)
        decisions = decide(fallback, records, [w for w in rows if w.split == "test"], base)
        predictions["benign_votes"] = decisions.votes.numpy()
        predictions["hybrid_prediction"] = decisions.predictions.numpy()
        result["power_fallback"] = {
            "reference_rows": len(fallback.labels),
            "validation": validation,
            "test": audit(truth, base, decisions),
            "metrics": metrics(truth, decisions.predictions),
        }
        print("Power test", result["power_fallback"]["test"])
        print(f"Hybrid macro F1 {result['power_fallback']['metrics']['macro_f1']:.4f}")
    predictions.to_csv(output / "predictions.csv", index=False)
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Selected epoch {best_epoch}. Test macro F1 {result['macro_f1']:.4f}.")
    return result


def arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, default=Path("data/Graphs"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--model", choices=MODELS, default="gatv2")
    parser.add_argument(
        "--power-fallback",
        action="store_true",
        help="Fit and compare the power rule on full recordings with GATv2",
    )
    parser.add_argument(
        "--coverage",
        choices=["observed", "common"],
        default="observed",
        help="Use all observations or truncate telemetry-only records to the shorter log",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    if args.power_fallback and (args.model != "gatv2" or args.coverage != "observed"):
        parser.error("--power-fallback requires --model gatv2 and --coverage observed")
    if min(args.epochs, args.batch_size, args.threads, args.patience) < 1 or args.hidden < 2:
        parser.error("Expected positive counts and at least two hidden channels")
    return args


if __name__ == "__main__":
    run(arguments())
