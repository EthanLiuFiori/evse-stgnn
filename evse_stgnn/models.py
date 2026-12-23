"""GATv2 and recurrent baselines adapted from the EVSE-B experiment notebook."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv, GATv2Conv, HeteroConv, Linear, global_mean_pool
from torch_geometric.utils import scatter

from .data import CLASSES, FORWARD, REVERSE, STEPS

MODELS = ("gatv2", "gat", "lstm", "edge-gru")


def groups(batch: Batch, kind: str) -> Tensor:
    """Map each node to a unique (sequence, step) pair in this minibatch."""
    return batch[kind].batch * STEPS + batch[kind].step


class DynamicHeteroGATv2Encoder(nn.Module):
    def __init__(
        self,
        metadata: tuple[Sequence[str], Sequence[tuple[str, str, str]]],
        hidden_channels: int,
        num_layers: int,
        heads: int,
        dropout: float,
        default_node_feature_dim: int = 1,
        node_feature_dims: Mapping[str, int] | None = None,
        edge_attr_dims: Mapping[tuple[str, str, str], int] | None = None,
    ) -> None:
        super().__init__()
        self.node_types = list(metadata[0])
        self.edge_types = list(metadata[1])
        if set(self.edge_types) != {FORWARD, REVERSE} or set(self.node_types) != {"ev", "evse"}:
            raise ValueError("Expected one incoming communication relation per node type")
        self.hidden_channels = hidden_channels
        self.default_node_feature_dim = default_node_feature_dim
        self.expected_node_feature_dims = dict(node_feature_dims or {})
        self.expected_edge_attr_dims = dict(edge_attr_dims or {})

        self.node_proj = nn.ModuleDict(
            {
                node_type: Linear(
                    self.expected_node_feature_dims.get(node_type, default_node_feature_dim),
                    hidden_channels,
                )
                for node_type in self.node_types
            }
        )
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            relation_convs = {
                edge_type: GATv2Conv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                    heads=heads,
                    concat=False,
                    add_self_loops=False,
                    edge_dim=self.expected_edge_attr_dims.get(edge_type)
                    if self.expected_edge_attr_dims.get(edge_type, 0) > 0
                    else None,
                    dropout=dropout,
                )
                for edge_type in self.edge_types
            }
            self.convs.append(HeteroConv(relation_convs, aggr="sum"))
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: Batch, *, attention: bool = False):
        x = {kind: F.elu(self.node_proj[kind](batch[kind].x)) for kind in self.node_types}
        weights = {}
        # Empty steps use the residual alone. A convolution bias from an unrelated
        # sequence in the same batch must never change these steps.
        connected = {}
        for relation in self.edge_types:
            dst = relation[2]
            step = groups(batch, dst)
            active = step[batch[relation].edge_index[1]]
            connected[dst] = torch.bincount(active, minlength=batch.num_graphs * STEPS)[step] > 0
        for i, layer in enumerate(self.convs):
            updates = {}
            for relation in self.edge_types:
                src, _, dst = relation
                edges = batch[relation]
                args = ((x[src], x[dst]), edges.edge_index, edges.edge_attr)
                conv = layer.convs[relation]
                if attention and i == len(self.convs) - 1:
                    update, (_, alpha) = conv(*args, return_attention_weights=True)
                    weights[relation] = alpha.mean(dim=-1)
                else:
                    update = conv(*args)
                updates[dst] = torch.where(connected[dst][:, None], F.elu(x[dst] + update), x[dst])
            x = {kind: self.dropout(value) for kind, value in updates.items()}
        pooled = [
            global_mean_pool(x[kind], groups(batch, kind), size=batch.num_graphs * STEPS)
            for kind in self.node_types
        ]
        return torch.stack(pooled).mean(0).view(batch.num_graphs, STEPS, -1), weights


class SpatialTemporalHeteroGATv2(nn.Module):
    def __init__(
        self,
        metadata: tuple[Sequence[str], Sequence[tuple[str, str, str]]],
        num_classes: int,
        hidden_channels: int = 96,
        gat_layers: int = 2,
        gat_heads: int = 4,
        temporal_layers: int = 1,
        temporal_kind: str = "gru",
        dropout: float = 0.2,
        default_node_feature_dim: int = 1,
        node_feature_dims: Mapping[str, int] | None = None,
        edge_attr_dims: Mapping[tuple[str, str, str], int] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.encoder = DynamicHeteroGATv2Encoder(
            metadata=metadata,
            hidden_channels=hidden_channels,
            num_layers=gat_layers,
            heads=gat_heads,
            dropout=dropout,
            default_node_feature_dim=default_node_feature_dim,
            node_feature_dims=node_feature_dims,
            edge_attr_dims=edge_attr_dims,
        )
        if temporal_kind.lower() not in {"gru", "lstm"}:
            raise ValueError("Expected GRU or LSTM")
        rnn_cls = nn.GRU if temporal_kind.lower() == "gru" else nn.LSTM
        self.temporal_kind = temporal_kind.lower()
        self.temporal = rnn_cls(
            hidden_channels,
            hidden_channels,
            num_layers=temporal_layers,
            batch_first=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )
        self.anomaly_head = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, batch: Batch, *, auxiliary: bool = False):
        embeddings, _ = self.encoder(batch)
        sequence, _ = self.temporal(embeddings)
        final = sequence[:, -1]
        logits = self.classifier(final)
        if auxiliary:
            return logits, self.anomaly_head(final).squeeze(-1)
        return logits

    @torch.no_grad()
    def extract_attention(self, batch: Batch):
        """Return last-layer, head-averaged weights in each relation's edge order."""
        training = self.training
        try:
            self.eval()
            return self.encoder(batch, attention=True)[1]
        finally:
            self.train(training)


class HomogeneousTemporalBaseline(nn.Module):
    def __init__(
        self,
        node_widths: Mapping[str, int],
        num_classes: int,
        hidden_channels: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_widths = dict(node_widths)
        self.global_width = max(self.node_widths.values()) if self.node_widths else 1
        self.input_proj = nn.Linear(self.global_width, hidden_channels)
        self.conv = GATConv(hidden_channels, hidden_channels, heads=4, concat=False)
        self.temporal = nn.GRU(hidden_channels, hidden_channels, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_channels, num_classes)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: Batch) -> Tensor:
        node_x = [
            F.pad(batch[k].x, (0, self.global_width - width))
            for k, width in self.node_widths.items()
        ]
        vertices = F.elu(self.input_proj(torch.cat(node_x)))
        edges = batch[FORWARD].edge_index.clone()
        edges[1] += len(batch["ev"].x)
        links = torch.cat([edges, edges.flip(0)], dim=1)
        h = self.dropout(F.elu(self.conv(vertices, links)))
        step = torch.cat([groups(batch, k) for k in self.node_widths])
        pooled = global_mean_pool(h, step, size=batch.num_graphs * STEPS)
        output, _ = self.temporal(pooled.view(batch.num_graphs, STEPS, -1))
        return self.classifier(output[:, -1])


def moments(x: Tensor, index: Tensor, size: int) -> tuple[Tensor, Tensor]:
    mean = global_mean_pool(x, index, size=size)
    variance = global_mean_pool((x - mean[index]).square(), index, size=size)
    return mean, variance.sqrt()


class FlatLSTMBaseline(nn.Module):
    def __init__(
        self,
        node_widths: Mapping[str, int],
        num_classes: int,
        hidden_channels: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_widths = dict(node_widths)
        input_dim = max(1, sum(width * 2 for width in self.node_widths.values()))
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_channels), nn.GELU(), nn.Dropout(dropout)
        )
        self.temporal = nn.LSTM(hidden_channels, hidden_channels, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_channels, num_classes)
        )

    def forward(self, batch: Batch) -> Tensor:
        parts = []
        for kind in self.node_widths:
            parts.extend(moments(batch[kind].x, groups(batch, kind), batch.num_graphs * STEPS))
        features = self.input_proj(torch.cat(parts, dim=-1))
        output, _ = self.temporal(features.view(batch.num_graphs, STEPS, -1))
        return self.classifier(output[:, -1])


class EdgeStatsGRUBaseline(nn.Module):
    """Pool communication attributes and counts without node features."""

    def __init__(
        self, edge_width: int, num_classes: int, hidden_channels: int, dropout: float = 0.2
    ):
        super().__init__()
        self.input_dim = 1 + 3 * edge_width
        self.input_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(hidden_channels, hidden_channels, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(self, batch: Batch) -> Tensor:
        flow = batch[FORWARD]
        index = groups(batch, "ev")[flow.edge_index[0]]
        size = batch.num_graphs * STEPS
        count = torch.bincount(index, minlength=size).float().log1p()[:, None]
        mean, std = moments(flow.edge_attr, index, size)
        peak = scatter(flow.edge_attr, index, dim=0, dim_size=size, reduce="max")
        features = self.input_proj(torch.cat([count, mean, std, peak], dim=-1))
        output, _ = self.temporal(features.view(batch.num_graphs, STEPS, -1))
        return self.classifier(output[:, -1])


def build_model(name: str, node_width: int, edge_width: int, hidden: int = 96) -> nn.Module:
    dims = {"ev": 1, "evse": node_width}
    if name == "gatv2":
        return SpatialTemporalHeteroGATv2(
            (list(dims), [FORWARD, REVERSE]),
            len(CLASSES),
            hidden_channels=hidden,
            node_feature_dims=dims,
            edge_attr_dims={FORWARD: edge_width, REVERSE: edge_width},
        )
    if name == "gat":
        return HomogeneousTemporalBaseline(dims, len(CLASSES), hidden)
    if name == "lstm":
        return FlatLSTMBaseline(dims, len(CLASSES), hidden)
    if name == "edge-gru":
        return EdgeStatsGRUBaseline(edge_width, len(CLASSES), hidden)
    raise ValueError(f"Unknown model: {name}")
