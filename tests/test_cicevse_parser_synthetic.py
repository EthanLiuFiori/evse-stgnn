from pathlib import Path

import pandas as pd

from cicevse_parser import CICEVSEHeteroGraphParser, CICEVSEParserConfig
from cicevse_parser.cicevse_to_heterodata import EDGE_TYPE


def test_synthetic_cicevse_graph(tmp_path: Path) -> None:
    network_csv = tmp_path / "network.csv"
    host_csv = tmp_path / "host.csv"
    power_csv = tmp_path / "power.csv"

    pd.DataFrame(
        {
            "src_ip": ["10.0.0.2", "10.0.0.2", "10.0.0.3"],
            "dst_ip": ["192.168.1.10", "192.168.1.10", "192.168.1.10"],
            "requested_timestamp": [0.10, 0.70, 1.20],
            "protocol": ["TCP", "TCP", "UDP"],
            "flow_duration": [10, 20, 30],
            "total_fwd_packets": [1, 2, 3],
            "total_length_of_fwd_packets": [100, 200, 300],
            "Scenario": ["Benign", "DoS", "Benign"],
            "Label": ["Benign", "Attack", "Benign"],
        }
    ).to_csv(network_csv, index=False)

    pd.DataFrame(
        {
            "timestamp": [0.2, 0.8, 1.3],
            "instructions": [1000, 2000, 3000],
            "cache-misses": [10, 20, 30],
            "kmem_kfree": [1, 2, 3],
        }
    ).to_csv(host_csv, index=False)

    pd.DataFrame(
        {
            "Time": [0.1, 0.9, 1.4],
            "Shunt_voltage_mV": [1.0, 3.0, 5.0],
            "Bus_voltage": [12.0, 12.5, 13.0],
            "Current_mA": [100.0, 300.0, 500.0],
            "Power_mw": [1200.0, 3600.0, 6500.0],
        }
    ).to_csv(power_csv, index=False)

    parser = CICEVSEHeteroGraphParser(
        CICEVSEParserConfig(
            window_seconds=1.0,
            chunksize=2,
            network_feature_columns=[
                "flow_duration",
                "total_fwd_packets",
                "total_length_of_fwd_packets",
            ],
            network_categorical_columns=["protocol"],
            include_mapping_metadata=True,
        )
    )

    data = parser.parse([str(network_csv)], [str(host_csv)], [str(power_csv)])

    assert data["ev"].num_nodes == 2
    assert data["evse"].num_nodes == 2
    assert data["evse"].host_observed.tolist() == [True, True]
    assert data["evse"].power_observed.tolist() == [True, True]
    assert data[EDGE_TYPE].num_edges == 2
    assert data[EDGE_TYPE].edge_attr.shape[1] == 6
    assert data[EDGE_TYPE].y.tolist() == [1, 0]
    assert data["evse"].y.tolist() == [1, 0]
    assert "instructions" in data.parser_metadata["evse_feature_columns"]
    assert "protocol_tcp" in data.parser_metadata["edge_attr_columns"]
