from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import R1Model
from src.single_modality import CodeBERTOnlyModel, TransformerConvOnlyModel


class ModelSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs/main.json").read_text(encoding="utf-8")
        )

    def graph_batch(self) -> Batch:
        graph = Data(
            x=torch.rand(6, self.config["num_node_features"]),
            edge_index=torch.tensor(
                [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]],
                dtype=torch.long,
            ),
            edge_type=torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        )
        return Batch.from_data_list([graph, graph])

    def test_fusion_variants(self) -> None:
        text_embeddings = torch.rand(2, self.config["codebert_hidden_dim"])
        for fusion in ("sdca", "gated", "max", "crossatt"):
            model = R1Model(self.config, fusion_strategy=fusion)
            logits = model(self.graph_batch(), text_embeddings, torch.device("cpu"))
            self.assertEqual(tuple(logits.shape), (2, self.config["num_classes"]))

    def test_unimodal_models(self) -> None:
        graph_model = TransformerConvOnlyModel(self.config)
        graph_logits = graph_model(
            self.graph_batch(),
            None,
            torch.device("cpu"),
        )
        self.assertEqual(tuple(graph_logits.shape), (2, self.config["num_classes"]))

        text_model = CodeBERTOnlyModel(self.config)
        text_logits = text_model(
            None,
            torch.rand(2, self.config["codebert_hidden_dim"]),
            torch.device("cpu"),
        )
        self.assertEqual(tuple(text_logits.shape), (2, self.config["num_classes"]))


if __name__ == "__main__":
    unittest.main()
