"""Replay three EVSE-B test sequences with a saved paired checkpoint."""

import argparse
import csv
import tkinter as tk
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk

CASES = (
    ("benign_charging_5s", 322, "Charging · 322"),
    ("benign_charging_5s", 324, "Charging · 324"),
    ("udp_flood_idle_5s", 0, "UDP flood · 0"),
)
HEADERS = ("Sequence · start", "Actual", "Graph model", "Benign votes", "Final")


def load_replay(run: Path, graph_dir: Path):
    import torch

    from .data import CLASSES, load_graph
    from .power import K
    from .predict import CheckpointPredictor

    torch.set_num_threads(2)
    model = CheckpointPredictor(run / "hybrid.pt")
    graphs = {
        name: load_graph(graph_dir / f"{name}.pt") for name in dict.fromkeys(c[0] for c in CASES)
    }
    with (run / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    records = {(r["record"], int(r["start"])): r for r in rows}
    benign = [r for r in rows if int(r["label"]) == 0]
    attacks = [r for r in rows if int(r["label"]) != 0]
    corrected = sum(int(r["predicted"]) != 0 and int(r["hybrid_prediction"]) == 0 for r in benign)
    changed = sum(r["predicted"] != r["hybrid_prediction"] for r in attacks)
    summary = (
        f"{corrected} of {len(benign)} benign sequences had a false alarm corrected.\n"
        f"{changed} of {len(attacks)} attack predictions changed."
    )

    def replay():
        results = []
        for name, start, title in CASES:
            row = records[name, start]
            scores, final, votes = model.infer(graphs[name], start)
            base = max(scores, key=scores.get)
            expected = (
                CLASSES[int(row["predicted"])],
                CLASSES[int(row["hybrid_prediction"])],
                int(row["benign_votes"]),
            )
            if (base, final, votes) != expected:
                raise ValueError(f"Replay differs from saved predictions for {title}.")
            vote = "Skipped" if votes < 0 else f"{votes} / {K}"
            results.append((title, CLASSES[int(row["label"])], base, vote, final))
        return results

    return replay, f"Saved test split · {len(rows)} sequences", summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, type=Path, help="Folder with hybrid.pt and predictions.csv"
    )
    parser.add_argument("--graphs", required=True, type=Path, help="Graph export used for this run")
    args = parser.parse_args()

    root = tk.Tk()
    root.title("EV charger intrusion detection")
    root.minsize(root.winfo_pixels("6.9i"), 1)
    paper, ink, muted, green = "#f7f6f1", "#202620", "#535e54", "#205c43"
    root.configure(bg=paper)
    panel = tk.Frame(root, bg=paper, padx=24, pady=18)
    panel.pack(fill="both", expand=True)

    def label(parent, text, size, *, bold=False, color=ink):
        return tk.Label(
            parent,
            text=text,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            bg=paper,
            fg=color,
            anchor="w",
            justify="left",
            padx=0,
            pady=0,
        )

    label(panel, "EV charger intrusion detection", 21, bold=True).pack(anchor="w")
    label(panel, f"CICEVSE2024  /  EVSE-B  /  Run {args.run.name}", 11, color=muted).pack(
        anchor="w"
    )
    table = tk.Frame(panel, bg=paper, pady=14)
    table.pack(fill="x")
    fields = []
    for column, header in enumerate(HEADERS):
        table.columnconfigure(column, weight=1, uniform="results")
        label(table, header, 11, bold=True).grid(
            row=0, column=column, sticky="w", padx=(0, 18), pady=3
        )
    ttk.Separator(table).grid(row=1, column=0, columnspan=len(HEADERS), sticky="ew")
    for index, (_, _, title) in enumerate(CASES):
        cells = []
        for column in range(len(HEADERS)):
            cell = label(table, title if column == 0 else "—", 13, bold=column == 4)
            cell.grid(row=index + 2, column=column, sticky="w", padx=(0, 18), pady=5)
            cells.append(cell)
        fields.append(cells)
    heading = label(panel, "Saved test split", 11, bold=True)
    heading.pack(anchor="w")
    summary = label(panel, "Run the replay to see the paired results.", 13)
    summary.configure(height=2)
    summary.pack(anchor="w")
    footer = tk.Frame(panel, bg=paper, pady=8)
    footer.pack(fill="x")
    status = label(footer, "Loading checkpoint and graphs…", 11, color=muted)
    status.pack(side="left", fill="x", expand=True)
    button = tk.Button(
        footer,
        text="Run replay",
        bg=green,
        fg="white",
        font=("Segoe UI", 12, "bold"),
        padx=14,
        pady=4,
        state="disabled",
    )
    button.pack(side="right")

    pool = ThreadPoolExecutor(max_workers=1)

    def when_done(future, success: Callable):
        if not future.done():
            root.after(50, when_done, future, success)
            return
        try:
            value = future.result()
        except Exception as exc:
            status.configure(text=f"Replay unavailable: {exc}", wraplength=420)
            return
        success(value)

    def ready(prepared):
        compute, title, totals = prepared

        def display(rows):
            for cells, values in zip(fields, rows, strict=True):
                for cell, value in zip(cells, values, strict=True):
                    cell.configure(text=value)
            heading.configure(text=title)
            summary.configure(text=totals)
            status.configure(text="3 predictions verified against the saved run.")
            button.configure(state="normal", text="Replay again")

        def run():
            if str(button["state"]) == "disabled":
                return
            button.configure(state="disabled")
            status.configure(text="Running inference…")
            when_done(pool.submit(compute), display)

        status.configure(text="Ready to replay three recorded sequences.")
        button.configure(state="normal", command=run)
        button.focus_set()
        root.bind("<Return>", lambda _: run())

    when_done(pool.submit(load_replay, args.run, args.graphs), ready)
    try:
        root.mainloop()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
