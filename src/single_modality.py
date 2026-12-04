from __future__ import annotations

import torch
import torch.nn as nn

from .model import GraphEncoder


def make_classifier(
    input_dim: int,
    hidden_dim: int,
    num_classes: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, num_classes),
    )


class TransformerConvOnlyModel(nn.Module):
    def __init__(self, config: dict[str, object]) -> None:
        super().__init__()
        self.graph_encoder = GraphEncoder(
            in_dim=int(config["num_node_features"]),
            hidden_dim=int(config["gat_hidden_dim"]),
            out_dim=int(config["gat_out_dim"]),
            num_heads=int(config["gat_num_heads"]),
            dropout=float(config["dropout"]),
            use_edge_embeddings=bool(config["use_edge_embeddings"]),
            num_edge_types=int(config["num_edge_types"]),
        )
        self.classifier = make_classifier(
            int(config["gat_out_dim"]),
            int(config["classifier_hidden_dim"]),
            int(config["num_classes"]),
            float(config["classifier_dropout"]),
        )

    def forward(
        self,
        graph_batch: object,
        text_embeddings: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        del text_embeddings
        edge_type = None
        if bool(getattr(graph_batch, "edge_type", None) is not None):
            edge_type = graph_batch.edge_type.to(device)
        graph_embedding, _ = self.graph_encoder(
            graph_batch.x.to(device),
            graph_batch.edge_index.to(device),
            graph_batch.batch.to(device),
            edge_type=edge_type,
        )
        return self.classifier(graph_embedding)


class CodeBERTOnlyModel(nn.Module):
    def __init__(self, config: dict[str, object]) -> None:
        super().__init__()
        self.text_projection = nn.Linear(
            int(config["codebert_hidden_dim"]),
            int(config["text_proj_dim"]),
        )
        self.classifier = make_classifier(
            int(config["text_proj_dim"]),
            int(config["classifier_hidden_dim"]),
            int(config["num_classes"]),
            float(config["classifier_dropout"]),
        )

    def forward(
        self,
        graph_batch: object,
        text_embeddings: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        del graph_batch
        if text_embeddings is None:
            raise ValueError("CodeBERT-only model requires text embeddings")
        projected_text = self.text_projection(text_embeddings.to(device))
        return self.classifier(projected_text)


SINGLE_MODALITY_MODELS = {
    "transformerconv": TransformerConvOnlyModel,
    "codebert": CodeBERTOnlyModel,
}
