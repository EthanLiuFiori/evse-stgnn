# CICEVSE2024 inputs

The [Canadian Institute for Cybersecurity dataset page](https://www.unb.ca/cic/datasets/evse-dataset-2024.html) describes the testbed, labels and download process. Follow its terms. The experiment uses the EVSE-B subset. Place the extracted CSV files under the following paths relative to this repository.

```text
data/
  Network/   31 EVSE-B flow CSVs, one per scenario and operating state
  Host/EVSE-B-HPC-Kernel-Events-Combined.csv
  Power/EVSE-B-PowerCombined.csv
```

[Input manifest](../docs/inputs.json) lists the exact filenames, byte sizes and SHA-256 digests of the 33 inputs used here. It lets you check whether a different release, extraction or edit changed a file. The parser uses the NFStream flow CSVs. It does not read raw packet captures. Keep network inputs for other chargers outside this directory.

From the root, check the inputs and then create the graph directory.

```bash
python -m cicevse_parser.build_scenario_graphs --dry-run
python -m cicevse_parser.build_scenario_graphs --manifest-json
```

The dry run inspects the input schema and telemetry labels. A full export additionally checks graph shapes, communication features, label coverage and temporal links. Look for 37 files ending in `_5s.pt` and read `data/Graphs/final_parser_validation_report_5s.md`. Per-capture warnings about missing power rows are expected for this input set. Only 12 of 37 graphs had matched power readings.

For other locations, pass `--network-dir`, `--host-combined`, `--power-combined` and `--out-dir`. The Windows wrapper [run_parser_5s_windows.ps1](../scripts/run_parser_5s_windows.ps1) accepts equivalent path arguments. Use an empty output folder for a new export and pass the corresponding `--graphs` path when training. The separate `build_multi_window_graphs` module is a legacy combined-file utility. Its exports lack the scenario split contract.

Keep generated graphs, raw data, mappings and run folders private. Use only trusted local graph exports and checkpoints. Rebuild graphs in a fresh directory for the power experiment. The new parser records `host_observed` and `power_observed` before filling missing values. Earlier exports lack these masks. Hybrid checkpoints also contain derived training measurements.

## Attribution

E. D. Buedi, A. A. Ghorbani, S. Dadkhah and R. Ferreira. *Enhancing EV Charging Station Security Using A Multi-dimensional Dataset: CICEVSE2024*. [Dataset and author citation](https://www.unb.ca/cic/datasets/evse-dataset-2024.html).
