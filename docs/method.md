# From charging data to a prediction

## A single observation

The EVSE-B files contain network flows, hardware and kernel counters, and power readings. The parser matches rows by attack name and operating state. Some MaliciousEV captures have no matching operating state, so the parser falls back to the scenario name for those records. This can reuse telemetry from other states. Related network techniques stay together in the split.

Each modality starts at its own earliest valid timestamp. In a five-second bucket, two clients talking to one destination produce two source nodes, one station node and two directed communication edges. The parser adds a reverse relation so each client can receive information from the station. Source and destination identifiers determine connectivity. They are omitted from the learned feature vectors.

- **Station nodes.** Fifteen host counters are summed and four power channels are averaged within each bucket. The parser carries a prior observation forward for at most ten elapsed seconds, then uses zero. It never fills a missing target with the previous label.
- **Communication edges.** The 27 attributes sum packet counts, bytes, flow durations and six TCP flag counts for each of three directions. A flow is assigned to its start bucket. Its duration is a completed-flow statistic, so this is an offline analysis.
- **Client nodes.** Each active source has a constant feature of one. A bucket with no traffic has a zero placeholder and no communication edges. Empty steps keep their projected node information through the residual path.

The parser exports one graph per scenario and state. A station can have multiple destination nodes at the same timestamp. The model groups those nodes into one observation. Exported next/previous station links support timeline inspection. The model passes messages only within an observation and uses the GRU for changes across observations.

## Labels and partitions

The most specific target available comes from scenario membership and matching telemetry labels. It cannot establish the precise onset of an intrusion. If several classes appear in a sequence, priority runs from backdoor to cryptojacking, denial of service, reconnaissance and finally benign. These class fields stay out of the feature tensors.

[Sequence construction](../evse_stgnn/data.py) uses 12 observations, normally advancing two steps. A final end-aligned sequence covers an odd tail. Each record is processed separately. The split is fixed across models and seeds within each coverage rule.

| Source | Training | Validation | Test |
| --- | --- | --- | --- |
| Network | Remaining eight techniques | SYN flood, vulnerability scan | TCP flood, UDP flood, service detection |
| Telemetry only | First block | Middle block | Last block |

The six telemetry-only records represent benign activity, backdoor and cryptojacking in idle and charging states. Boundaries fall at 65% and 80% of each record. Training ends at least 12 observations before the first boundary. Testing starts at least 12 observations after the second. A sequence must fit entirely in one retained block. Related windows in a block still overlap.

Feature means and population standard deviations use only unique training rows. Reverse edges reuse forward values. Constant features use a scale of one. The scaler tensors and ordered feature names travel with the checkpoint.

## Models and selection

[The main model](../evse_stgnn/models.py) projects the two node types separately into 96 channels. Two relation-specific GATv2 layers use four attention heads, residual updates and dropout of 0.2. Pooling averages nodes of each type and then averages the two types. A single-layer GRU consumes the 12 pooled vectors. Its final state feeds a five-class head and an auxiliary binary head. Attention is available for inspection. With a single incoming edge its normalized weight is necessarily one, so a large weight alone says little about a feature's importance.

The homogeneous GAT combines padded node features and ignores edge attributes. The flat LSTM sees node means and standard deviations per type. The edge GRU sees the log edge count, means, standard deviations and maxima of forward-edge attributes. These models use different input summaries. The comparison cannot isolate the causal effect of attention alone.

[Training](../evse_stgnn/train.py) uses shuffled batches of 32 and inverse-frequency weighted cross-entropy. The GATv2 model adds 0.25 times the binary loss. AdamW starts at 0.001 with weight decay 0.0001 and gradient clipping at 2. The scheduler halves the rate on a validation loss plateau. The run retains the earliest highest validation macro F1, stops after seven epochs without an improvement and caps training at 50 epochs. Final predictions take the largest class score.

Each run writes `split.csv`, `history.csv`, `best.pt`, `predictions.csv` and `metrics.json`. The `start` field is a zero-based observation index. Use the same graph export and checkpoint when replaying a prediction. Local artifacts may contain environment paths. Only aggregate metrics and input file digests are tracked here.

## Optional power fallback

The [power classifier](../evse_stgnn/power.py) is separate from the neural network. It uses two observation masks recorded before carry-forward or zero filling. A measured zero on the host still counts as a reading. The masks are not GNN inputs.

1. Use training sequences from the six telemetry-only records, including those with host data. Retain only power buckets with a source timestamp. Reject absent, entirely zero or nonfinite samples. Compute one median per channel: shunt voltage, bus voltage, current and power.
2. Keep one copy of each distinct vector and label pair (225 references in these runs). Fit a separate standard scaler on those references and use Euclidean distance with five equally weighted neighbors. Overlap still makes nearby examples correlated.
3. At prediction time, skip the rule if any host sample or communication edge is present or there is no usable power. Otherwise, change the prediction to benign only for a unanimous benign vote. Neither the filename nor the target enters this decision.
4. Save a hybrid checkpoint only if validation includes eligible attacks, at least one benign error is corrected and no attack prediction changes. A failed check stops the paired run before test scoring and leaves the base checkpoint intact.

The flag `--power-fallback` requires GATv2 and full recordings. The [paired runner](../evse_stgnn/experiment.py) repeats the procedure for three seeds. Each run stores the GNN as `best.pt` and the same weights with the reference vectors as `hybrid.pt`. Keep both private. The class score columns and `predicted` in `predictions.csv` always describe the base model. The optional `benign_votes` column is -1 when skipped and 0 through 5 otherwise. Read `hybrid_prediction` for the final label. In Python, `predict.classify` returns base scores and `predict.infer` returns those scores, the final label and votes.

## Revision history

The earlier project combined a CSV parser with a large research notebook. It implemented heterogeneous attention, temporal pooling, an auxiliary anomaly head, grouped and chronological splits, benchmarks and attention inspection. The release separates those responsibilities into importable modules and a shorter [walkthrough](../notebooks/evse_stgnn_pipeline.ipynb).

| Finding | Change and check |
| --- | --- |
| An extra timestamp made communication tensors one column too wide. An earlier schema repair replaced them with zeros in all 31 network graphs. | Drop the named timestamp before enforcing shape and order. The [regression test](../tests/test_pipeline.py) checks an actual measurement survives. |
| A scaler used the leading part of every file before the sequence split. | Fit once on the retained training rows. The test sets large holdout values and checks that the training means stay fixed. |
| Adjacent rows could be a minute apart. | Limit forward fill by elapsed time and record each sequence's duration. |
| Multiple notebook definitions and report-only defaults made fresh runs hard to follow. | Separate training, inference and reporting. No report step edits existing predictions or retunes a threshold. |
| The notebook processed one graph at a time. | Batch disconnected snapshots, relabel client nodes per step and check that an unrelated example cannot alter an empty step's prediction. |

OpenAI Codex assisted with this release, including the parser corrections, model extraction and batching, experimental design, reruns, tests, demo and documentation. Earlier development also used coding assistance. Historical one-off migrations, reporting patches and the post-hoc calibration workflow remain outside the release.

## References

- [CICEVSE2024, Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/evse-dataset-2024.html)
- [Brody, Alon and Yahav, *How Attentive are Graph Attention Networks?*](https://arxiv.org/abs/2105.14491)
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)
