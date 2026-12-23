# Graph attention for EV charger intrusion detection

Can a model tell a change in charging-station behavior from a change in the way its sensors were recorded?

This project uses network flows, host counters and power measurements from [CICEVSE2024](https://www.unb.ca/cic/datasets/evse-dataset-2024.html). It builds a graph for each time step and uses a recurrent model to classify sequences as benign, denial of service, reconnaissance, backdoor or cryptojacking.

The graph model called all 66 benign test sequences a backdoor. In training, 12 benign observations covered a minute and included host readings. In testing, they covered **11 minutes and 5 seconds** and only the power log was still recording.

## What changed when only power was available?

An optional second classifier compares power readings to training examples. It can return benign only when there are no host observations or communication edges and all five nearest neighbors vote benign. The original GNN prediction is kept alongside the final decision.

| Full recordings, same 516 test sequences | Benign correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| GATv2 + GRU | 0/66 | 78.17% | 0.5534 |
| GATv2 + GRU with power fallback | 47/66 | 87.27% | 0.7340 |

These are means over three seeds on one split. The fallback recovered all 38 idle sequences and 9 of 28 charging sequences. **None of the 450 attack predictions changed in any run.** Both systems still mislabeled all 43 cryptojacking sequences as backdoor. The test failures informed the design, so this comparison is exploratory. New recordings are needed to measure the risk of suppressing a real alert.

The flat LSTM baseline scored 0.6804 macro F1. The [coverage experiment](docs/results.md#shared-duration) also shows why trimming the logs can make every model look different.

[Results and limitations](docs/results.md) · [How the pipeline works](docs/method.md) · [Notebook](notebooks/evse_stgnn_pipeline.ipynb)

## Run the demo

Use 64-bit Python 3.13 and run these commands from the repository root. A CPU is enough. The demo creates temporary CSV files, trains a small graph model and prints five predictions and two attention weights. A separate example switches the host log on and off to show when the fallback runs. Both examples are synthetic.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m evse_stgnn.demo
```

**Linux or macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m evse_stgnn.demo
```

The remaining examples use `python` from the virtual environment. On Windows, use `.\.venv\Scripts\python` in its place.

## Reproduce the experiment

The [notebook](notebooks/evse_stgnn_pipeline.ipynb) reads the committed [paired results](docs/paired.json) and the original four-model comparison without downloading data. To print just the four-model comparison:

```bash
python -m evse_stgnn.report docs/benchmark.json
```

For full training, follow the [input guide](data/README.md) first. Each command that writes a training run needs a new output directory.

```bash
python -m cicevse_parser.build_scenario_graphs --manifest-json
python -m evse_stgnn.experiment --output runs/sensor
python -m evse_stgnn.predict runs/sensor/42/best.pt data/Graphs/benign_charging_5s.pt --start 322
python -m evse_stgnn.predict runs/sensor/42/hybrid.pt data/Graphs/benign_charging_5s.pt --start 322
```

The two predictions use the same trained weights. For one run, use `python -m evse_stgnn.train --output runs/first --power-fallback`. Omit the flag for the GNN alone.

To run all four base models with both coverage rules and three seeds:

```bash
python -m evse_stgnn.benchmark --output runs/comparison
python -m evse_stgnn.report runs/comparison/summary.json --figure runs/comparison/coverage.png
```

## Code and checks

| Location | Purpose |
| --- | --- |
| [Parser](cicevse_parser/build_scenario_graphs.py) | Match captures to telemetry, align local clocks and validate graph exports |
| [Sequences](evse_stgnn/data.py) | Partition records, fit training scalers and isolate time steps |
| [Models](evse_stgnn/models.py) | GATv2 encoder, GRU, auxiliary head, attention inspection and three baselines |
| [Training](evse_stgnn/train.py) | Select a checkpoint and export metrics, training history and predictions |
| [Power fallback](evse_stgnn/power.py) | Fit the neighbor index, decide when to abstain and audit changed predictions |
| [Tests](tests/) | Check parsing, splits, graph batching, gradients and published scores |

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

## Project history

The original UT Dallas STEM Bridge project was a collaboration between Adrian Lee, William Leung, Irene Liu, Ethan Liu and Ryan Ma, advised by Jie Zhang with graduate assistants Nanhong Liu and Hannan Chen. This repository is a follow-up analysis of that work. OpenAI Codex assisted with the code revision, experiment design, fallback implementation, reruns, verification and writing. See the [engineering notes](docs/method.md#revision-history) for details.

This is an offline experiment on one testbed. The dataset, derived training examples and trained weights are excluded.
