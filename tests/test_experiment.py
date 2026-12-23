"""Exercise the public parser, training and prediction entry points without real data."""

import json
from pathlib import Path

import pandas as pd
import pytest

from cicevse_parser.build_scenario_graphs import FLOW_FEATURES, main
from evse_stgnn.data import CLASSES
from evse_stgnn.predict import classify
from evse_stgnn.train import arguments, run


def test_csv_to_checkpoint(tmp_path, monkeypatch):
    names = json.loads((Path(__file__).resolve().parents[1] / "docs/inputs.json").read_text())
    monkeypatch.chdir(tmp_path)
    network = Path("data/Network")
    network.mkdir(parents=True)
    # An isolated, short observation series per capture keeps this test inexpensive.
    times = list(range(0, 80, 5))
    frame = pd.DataFrame(
        {
            "src_ip": "192.0.2.1",
            "dst_ip": "192.0.2.10",
            "bidirectional_first_seen_ms": [1700000000000 + t * 1000 for t in times],
            **{col: range(1, len(times) + 1) for col in FLOW_FEATURES},
        }
    )
    for entry in names:
        if entry["file"].startswith("data/Network/"):
            frame.to_csv(entry["file"], index=False)
    labels = pd.DataFrame(
        [
            (state, attack, t)
            for state in ("idle", "charging")
            for attack in ("none", "backdoor", "cryptojacking")
            for t in range(0, 600, 5)
        ],
        columns=["State", "Attack", "time"],
    )
    Path("data/Host").mkdir()
    Path("data/Power").mkdir()
    labels.assign(instructions=labels.time + 1).to_csv(
        "data/Host/EVSE-B-HPC-Kernel-Events-Combined.csv", index=False
    )
    labels.assign(power_mw=2.0).to_csv("data/Power/EVSE-B-PowerCombined.csv", index=False)
    assert main(["--dry-run"]) == []
    assert not Path("data/Graphs").exists()
    paths = main(["--manifest-json"])
    assert len(paths) == 37
    with pytest.raises(FileExistsError):
        main([])
    args = arguments(["--output", "runs/test", "--epochs", "1", "--hidden", "8"])
    result = run(args)
    assert result["best_epoch"] == 1
    with pytest.raises(FileExistsError):
        run(args)
    scores = classify(Path("runs/test/best.pt"), Path("data/Graphs/udp_flood_idle_5s.pt"), 0)
    assert tuple(scores) == CLASSES
    assert sum(scores.values()) == pytest.approx(1.0)
    predictions = pd.read_csv("runs/test/predictions.csv")
    sample = predictions.query("record == 'udp_flood_idle_5s' and start == 0").iloc[0]
    for label in CLASSES:
        assert scores[label] == pytest.approx(sample[label], abs=1e-5)
