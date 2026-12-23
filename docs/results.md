# What happens when the host log ends?

In the full-recording experiment, every benign and cryptojacking test sequence covered 665 seconds. Every training sequence covered 60 or 65 seconds. The model had to classify observations collected at a cadence it had never seen in training.

The pattern is especially clear in the charging-state benign recording. After aligning the start of each log, host readings ended at about 1,458 seconds. The power log continued to 7,140 seconds, with timestamps rounded to minutes. Twelve one-minute-spaced readings occupy eleven gaps plus the final five-second bucket. That is where the 665 seconds come from.

## Paired power experiment

After reviewing the test errors, the follow-up tested a narrower question. Could the system recognize normal operation when the only remaining signal was power? Both decisions use exactly the same GATv2 weights and the same 516 full-recording test sequences in each run. All 261 benign training sequences included host observations. None of the 66 benign test sequences did.

| Outcome | GNN | With fallback |
| --- | ---: | ---: |
| Correct idle benign | 0/38 | 38/38 |
| Correct charging benign | 0/28 | 9/28 |
| False alarms | 66/66 | 19/66 |
| Benign recall | 0.00% | 71.21% |
| Accuracy | 78.17% | 87.27% |
| Balanced accuracy | 59.21% | 73.46% |
| Macro F1 | 0.5534 | 0.7340 |

Counts are per run. Rates are means over seeds 42, 43 and 44. In each run, the rule could act on 184 test sequences: 66 benign, 75 backdoor and 43 cryptojacking. It changed only 47 benign predictions, all from backdoor to benign. The remaining 19 false alarms all occurred during charging. None of the 450 attack predictions changed. This preserves attack recall on these recordings, but precision and F1 can still change as false alarms disappear. One attack was already classified as benign in seed 43. Both systems got the attack type wrong on all 43 cryptojacking sequences in every run.

Only 17 validation sequences qualified: three benign and 14 cryptojacking. The rule recovered one benign sequence per seed and changed no validation attack decisions. No eligible validation example represented backdoor. The [selection check](method.md#optional-power-fallback) therefore has very limited coverage. A unanimous vote can still silence a real alert.

The [paired metrics](paired.json) were produced on CPU with Python 3.13.7. Reloading both checkpoints and comparing the base predictions to the earlier benchmark confirmed the same labels for every sequence. Training excluded test examples, but the design was informed by these test results. This is a retrospective comparison, not an independent evaluation. The next test should use new sessions with synchronized sensors, including power-only periods for every class, and a rule fixed in advance.

## Full recordings

The default `observed` rule keeps all observed buckets in telemetry-only recordings. Test scores below are means over seeds 42, 43 and 44. The number in parentheses is the sample standard deviation of macro F1. Each class contributes equally to macro F1. Balanced accuracy is the mean recall across classes.

| Model | Macro F1 (SD) | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Heterogeneous GATv2 + GRU | 0.5534 (0.0029) | 0.7817 | 0.5921 |
| Homogeneous GAT + GRU | 0.6220 (0.1169) | 0.8185 | 0.6562 |
| Flat LSTM | 0.6804 (0.0253) | 0.7952 | 0.7204 |
| Edge statistics + GRU | 0.4364 (0.0023) | 0.6854 | 0.4863 |

The following confusion matrix shows the heterogeneous model with seed 42. Rows are actual classes and columns are predictions. Across **all three seeds**, all 66 benign and 43 cryptojacking sequences were classified as backdoor. The model correctly recognized all 226 backdoor sequences, so accuracy alone hides a serious false-alarm problem.

| Actual / predicted | Benign | DoS | Recon | Backdoor | Cryptojacking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Benign | 0 | 0 | 0 | 66 | 0 |
| DoS | 0 | 90 | 4 | 0 | 0 |
| Reconnaissance | 0 | 0 | 87 | 0 | 0 |
| Backdoor | 0 | 0 | 0 | 226 | 0 |
| Cryptojacking | 0 | 0 | 0 | 43 | 0 |

## Shared duration

The `common` rule was introduced after inspecting the full-recording failure. For each telemetry-only record, it keeps observations through the end of the shorter log before recomputing the chronological boundaries. This changes the training and test populations. It also moves some observations between splits across protocols. Treat these numbers as exploratory.

| Model | Macro F1 (SD) | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Heterogeneous GATv2 + GRU | 0.9763 (0.0162) | 0.9806 | 0.9790 |
| Homogeneous GAT + GRU | 0.9891 (0.0055) | 0.9906 | 0.9916 |
| Flat LSTM | 0.9882 (0.0012) | 0.9906 | 0.9900 |
| Edge statistics + GRU | 0.4413 (0.0032) | 0.7228 | 0.4818 |

![Comparison of test macro F1 under the two coverage rules](coverage.png)

| Coverage | Train | Validation | Test | Benign | DoS | Recon | Backdoor | Cryptojacking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1,734 | 404 | 516 | 66 | 94 | 87 | 226 | 43 |
| Shared | 1,564 | 366 | 463 | 46 | 94 | 87 | 209 | 27 |

The last five columns give test support. The [24 run summaries](benchmark.json) include all class scores, confusion matrices, settings and selected epochs. The runs used CPU PyTorch 2.12.1 on Windows with Python 3.14.5. A second export under Python 3.13 reproduced all graph tensors and all 24 sets of predicted classes.

## Limits

- Sequences within a split overlap. Seeds vary optimization on one fixed partition. The reported spread does not measure generalization to new chargers.
- Only denial of service and reconnaissance have network captures here. A model can exploit which sensors are present. The graph's client nodes represent observed source addresses, which may include infrastructure.
- Two ICMP flood CSVs have identical bytes. Both stay in training, paired with their respective operating-state telemetry. They provide one independent network trace.
- Flow summaries can contain information from later in a flow. The model operates on completed captures, and independently zeroed clocks only approximate synchronization.
- The historical dataset informed this revision. A convincing follow-up would freeze the coverage rule, collect an independent set of synchronized recordings with all three sensors for each class, then compare the same models on unseen sessions.

## Historical audit

The original epoch-four checkpoint reproduced all 496 saved maximum-probability classifications. Accuracy was 0.7984 and macro F1 was 0.6255, with zero benign recall. A later threshold of 0.052 on the benign score raised apparent accuracy to 0.9294 after test inspection. That number is excluded from the benchmark. The original network graph exports had zero-valued communication features, and scaling could see held-out observations. The [revised experiment](method.md) uses different features, splits and preprocessing, so a direct before-and-after performance claim would be misleading.
