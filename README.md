# Graph attention for EV charger intrusion detection

Can a model tell a change in charging-station behavior from a change in the way its sensors were recorded?

This project uses network flows, host counters and power measurements from [CICEVSE2024](https://www.unb.ca/cic/datasets/evse-dataset-2024.html). It builds a graph for each time step and uses a recurrent model to classify sequences as benign, denial of service, reconnaissance, backdoor or cryptojacking.

## Results

The original checkpoint missed every benign test sequence. The follow-up asked whether power measurements could distinguish normal charging once the host log stopped. Preprocessing and the train/test partition changed between studies, so each comparison below uses its own test set.

### Original study · 496 test sequences

![Original checkpoint replay showing three models and a five-class confusion matrix. All 66 benign sequences were classified as reconnaissance or cryptojacking.](docs/figures/original-checkpoint.png)

**Figure 1. Original checkpoint replay.** Rows are true classes; columns are predictions. With the highest-scoring class as its decision, the graph model flagged 28 benign sequences as reconnaissance and 38 as cryptojacking. The flat LSTM had the highest accuracy and macro F1 of the three models shown.

| Decision rule for the same graph checkpoint | Accuracy | Macro F1 | Benign correct |
| --- | ---: | ---: | ---: |
| Highest-scoring class | 79.84% | 0.6255 | 0/66 |
| Benign score at least 0.052 | 92.94% | 0.8914 | 66/66 |

The second rule explains the higher accuracy in the original poster. Its threshold was selected after inspecting the test predictions. It recovered all 66 benign cases but also labeled 14 attacks benign. [Historical evaluation notes](docs/results.md#historical-audit)

### Follow-up study · 516 test sequences

On the revised full recordings, twelve benign observations spanned one minute during training and over eleven minutes during testing. By then, only the power log was still recording. The follow-up kept the graph model's weights fixed and added a second decision rule: when host readings and network edges are absent, usable power readings can override the prediction only if all five nearest training examples vote benign.

| Decision rule | Accuracy | Macro F1 | Benign correct | False alarms |
| --- | ---: | ---: | ---: | ---: |
| GATv2 + GRU | 78.17% | 0.5534 | 0/66 | 66 |
| Same model with power fallback | 87.27% | 0.7340 | 47/66 | 19 |

Accuracy and macro F1 are means over seeds 42, 43 and 44 on one split. In **each** run, the fallback recovered all 38 idle sequences and 9 of 28 charging sequences. All 450 attack predictions stayed the same, including the errors. [Paired run results](docs/paired.json)

![Two seed-42 confusion matrices. The fallback shifts 47 benign sequences from backdoor to benign. The four attack rows are identical.](docs/figures/paired-confusion.png)

**Figure 2. Where the decisions changed.** Each cell counts test sequences for seed 42. Read across the top row to see the reduction in false alarms. The bottom row shows a remaining failure: both rules classified all 43 cryptojacking sequences as backdoor. The test errors informed the fallback design; independent recordings would be needed to measure its effect on new sessions.

### How recording coverage affects the benchmark

![Test macro F1 for four models using full recordings and recordings trimmed to the duration shared by the host and power logs.](docs/coverage.png)

**Figure 3. Sensitivity to recording duration.** The flat LSTM scored 0.6804 macro F1 on full recordings. Trimming telemetry-only recordings to the shorter log changed the test population from 516 to 463 sequences and raised the graph model's mean macro F1 from 0.5534 to 0.9763. This tests the effect of a different coverage rule; the paired fallback comparison in Figure 2 uses full recordings throughout. [Coverage results](docs/results.md#shared-duration) · [24 benchmark runs](docs/benchmark.json)

[Methods](docs/method.md) · [Full results and limitations](docs/results.md) · [Analysis notebook](notebooks/evse_stgnn_pipeline.ipynb)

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

To replay three recorded sequences in a desktop window, use the saved paired run and its matching graph exports. The window loads the checkpoint once. Click **Run replay** or press **Enter** to compute the three predictions again. Each result is checked against the saved predictions. The totals cover the entire saved test split.

```bash
python -m evse_stgnn.replay --run runs/sensor/42 --graphs data/Graphs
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

The original UT Dallas STEM Bridge project was a collaboration between Adrian Lee, William Leung, Irene Liu, Ethan Liu and Ryan Ma, advised by Jie Zhang with graduate assistants Nanhong Liu and Hannan Chen. This repository is a follow-up analysis of that work. See the [engineering notes](docs/method.md#revision-history) for details.

The evaluation uses offline recordings from one testbed. The dataset, derived training examples and trained weights are excluded.
