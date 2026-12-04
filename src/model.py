from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import AttentionalAggregation, TransformerConv


class GraphEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = 7,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        use_edge_embeddings: bool = False,
        num_edge_types: int = 7,
    ) -> None:
        super().__init__()
        self.use_edge_embeddings = use_edge_embeddings
        self.out_dim = out_dim
        self.edge_embedding = (
            nn.Embedding(num_edge_types, num_edge_types)
            if use_edge_embeddings
            else None
        )
        edge_dim = num_edge_types if use_edge_embeddings else None
        self.conv1 = TransformerConv(
            in_dim,
            hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            edge_dim=edge_dim,
        )
        self.conv2 = TransformerConv(
            hidden_dim,
            hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            edge_dim=edge_dim,
        )
        self.conv3 = TransformerConv(
            hidden_dim,
            out_dim,
            heads=1,
            concat=False,
            edge_dim=edge_dim,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.attn_pool = AttentionalAggregation(gate_nn=nn.Linear(out_dim, 1))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_attr = None
        if self.edge_embedding is not None and edge_type is not None:
            edge_attr = self.edge_embedding(edge_type)

        h1 = self.dropout(
            F.relu(self.norm1(self.conv1(x, edge_index, edge_attr)))
        )
        h2_new = self.dropout(
            F.relu(self.norm2(self.conv2(h1, edge_index, edge_attr)))
        )
        h2 = h1 + h2_new
        h3 = self.dropout(
            F.relu(self.norm3(self.conv3(h2, edge_index, edge_attr)))
        )
        return self.attn_pool(h3, batch), h3


class SDCAFusion(nn.Module):
    def __init__(
        self,
        node_dim: int = 128,
        text_dim: int = 128,
        fusion_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.text_to_graph = nn.MultiheadAttention(
            embed_dim=node_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.graph_to_text = nn.MultiheadAttention(
            embed_dim=text_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(node_dim + text_dim, 2),
            nn.Softmax(dim=-1),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(node_dim + text_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        graph_embedding: torch.Tensor,
        text_embedding: torch.Tensor,
    ) -> torch.Tensor:
        graph_seq = graph_embedding.unsqueeze(1)
        text_seq = text_embedding.unsqueeze(1)
        text_to_graph = self.text_to_graph(
            text_seq,
            graph_seq,
            graph_seq,
            need_weights=False,
        )[0].squeeze(1)
        graph_to_text = self.graph_to_text(
            graph_seq,
            text_seq,
            text_seq,
            need_weights=False,
        )[0].squeeze(1)
        gate_weights = self.gate(
            torch.cat([text_to_graph, graph_to_text], dim=-1)
        )
        fused = (
            gate_weights[:, 0:1] * text_to_graph
            + gate_weights[:, 1:2] * graph_to_text
        )
        combined = torch.cat(
            [fused, text_embedding * graph_embedding],
            dim=-1,
        )
        return self.fusion_mlp(combined)


class R1Model(nn.Module):
    def __init__(
        self,
        config: dict[str, object],
        ablation: str = "none",
        fusion_strategy: str = "sdca",
    ) -> None:
        super().__init__()
        if ablation not in {"none", "no_gat", "no_codebert"}:
            raise ValueError(f"Unknown ablation: {ablation}")
        if fusion_strategy not in {"sdca", "gated", "max", "crossatt"}:
            raise ValueError(f"Unknown fusion strategy: {fusion_strategy}")
        self.ablation = ablation
        self.fusion_strategy = fusion_strategy
        if ablation == "no_gat":
            self.null_graph_embedding = nn.Parameter(
                torch.randn(int(config["gat_out_dim"])) * 0.02
            )
        if ablation == "no_codebert":
            self.null_text_embedding = nn.Parameter(
                torch.randn(int(config["text_proj_dim"])) * 0.02
            )
        self.gat = GraphEncoder(
            in_dim=int(config["num_node_features"]),
            hidden_dim=int(config["gat_hidden_dim"]),
            out_dim=int(config["gat_out_dim"]),
            num_heads=int(config["gat_num_heads"]),
            dropout=float(config["dropout"]),
            use_edge_embeddings=bool(config["use_edge_embeddings"]),
            num_edge_types=int(config["num_edge_types"]),
        )
        self.text_projection = nn.Linear(
            int(config["codebert_hidden_dim"]),
            int(config["text_proj_dim"]),
        )
        if fusion_strategy == "sdca":
            self.sdca = SDCAFusion(
                node_dim=int(config["gat_out_dim"]),
                text_dim=int(config["text_proj_dim"]),
                fusion_dim=int(config["fusion_dim"]),
                num_heads=int(config["gat_num_heads"]),
                dropout=float(config["dropout"]),
            )
        else:
            if fusion_strategy == "gated":
                self.gate = nn.Linear(
                    int(config["gat_out_dim"]) + int(config["text_proj_dim"]),
                    int(config["gat_out_dim"]),
                )
            if fusion_strategy == "crossatt":
                self.cross_attention = nn.MultiheadAttention(
                    embed_dim=int(config["gat_out_dim"]),
                    num_heads=int(config["gat_num_heads"]),
                    batch_first=True,
                )
            self.fusion_head = nn.Sequential(
                nn.Linear(int(config["gat_out_dim"]), int(config["fusion_dim"])),
                nn.ReLU(),
                nn.Dropout(float(config["dropout"])),
            )
        self.classifier = nn.Sequential(
            nn.Linear(int(config["fusion_dim"]), int(config["classifier_hidden_dim"])),
            nn.ReLU(),
            nn.Dropout(float(config["classifier_dropout"])),
            nn.Linear(int(config["classifier_hidden_dim"]), int(config["num_classes"])),
        )

    def forward(
        self,
        graph_batch: object,
        text_embeddings: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        batch_size = int(graph_batch.batch.max().item() + 1)
        edge_type = None
        if bool(getattr(graph_batch, "edge_type", None) is not None):
            edge_type = graph_batch.edge_type.to(device)
        if self.ablation == "no_gat":
            graph_embedding = self.null_graph_embedding.unsqueeze(0).expand(
                batch_size,
                -1,
            )
        else:
            graph_embedding, _ = self.gat(
                graph_batch.x.to(device),
                graph_batch.edge_index.to(device),
                graph_batch.batch.to(device),
                edge_type=edge_type,
            )
        if self.ablation == "no_codebert":
            projected_text = self.null_text_embedding.unsqueeze(0).expand(
                batch_size,
                -1,
            )
        else:
            projected_text = self.text_projection(text_embeddings.to(device))
        if self.fusion_strategy == "sdca":
            fused = self.sdca(graph_embedding, projected_text)
        else:
            if self.fusion_strategy == "gated":
                gate_weights = torch.sigmoid(
                    self.gate(torch.cat([graph_embedding, projected_text], dim=-1))
                )
                raw_fused = (
                    gate_weights * graph_embedding
                    + (1.0 - gate_weights) * projected_text
                )
            elif self.fusion_strategy == "max":
                raw_fused = torch.maximum(graph_embedding, projected_text)
            else:
                raw_fused = self.cross_attention(
                    projected_text.unsqueeze(1),
                    graph_embedding.unsqueeze(1),
                    graph_embedding.unsqueeze(1),
                    need_weights=False,
                )[0].squeeze(1)
            fused = self.fusion_head(raw_fused)
        return self.classifier(fused)
