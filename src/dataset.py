from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch as PyGBatch


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ManifestGraphDataset(Dataset):
    def __init__(
        self,
        graph_manifest: Path,
        split: str,
        embedding_path: Path | None,
        project_root: Path,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        rows = read_csv(graph_manifest)
        self.rows = [
            row
            for row in rows
            if row["status"] == "included" and row["split"] == split
        ]
        if not self.rows:
            raise ValueError(f"No included graph rows for split {split!r}")

        self.embeddings: dict[str, torch.Tensor] | None
        if embedding_path is None:
            self.embeddings = None
        else:
            payload = torch.load(
                embedding_path,
                map_location="cpu",
                weights_only=False,
            )
            self.embeddings = payload["embeddings"]
        self.project_root = project_root
        self.split = split
        self._graph_cache: dict[int, Any] = {}

        if self.embeddings is not None:
            missing = sorted(
                {
                    row["source_id"]
                    for row in self.rows
                    if row["source_id"] not in self.embeddings
                }
            )
            if missing:
                raise ValueError(
                    f"Missing CodeBERT embeddings for {len(missing)} "
                    f"sources in {split}: {missing[:5]}"
                )

        self.labels = [int(row["label_id"]) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        graph_path = self.project_root / row["graph_path"]
        if not graph_path.is_file():
            raise FileNotFoundError(graph_path)

        if index not in self._graph_cache:
            self._graph_cache[index] = torch.load(
                graph_path,
                map_location="cpu",
                weights_only=False,
            )
        data = self._graph_cache[index]
        manifest_label = int(row["label_id"])
        graph_label = int(data.label)
        if graph_label != manifest_label:
            raise ValueError(
                f"Label mismatch for {graph_path}: "
                f"graph={graph_label}, manifest={manifest_label}"
            )

        source_id = row["source_id"]
        text_embedding = (
            self.embeddings[source_id].float()
            if self.embeddings is not None
            else None
        )
        return {
            "data": data,
            "text_embedding": text_embedding,
            "label": manifest_label,
            "source_id": source_id,
            "graph_id": row["graph_path"],
            "contract_name": row.get("contract_name", ""),
        }

    def label_counts(self) -> dict[int, int]:
        return dict(Counter(self.labels))


def collate_manifest_graphs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    graph_batch = PyGBatch.from_data_list([item["data"] for item in batch])
    text_values = [item["text_embedding"] for item in batch]
    if all(value is None for value in text_values):
        text_embeddings = None
    elif any(value is None for value in text_values):
        raise ValueError("Batch mixes missing and present text embeddings")
    else:
        text_embeddings = torch.stack(text_values)
    return {
        "batch": graph_batch,
        "text_embs": text_embeddings,
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        "source_ids": [item["source_id"] for item in batch],
        "graph_ids": [item["graph_id"] for item in batch],
        "contract_names": [item["contract_name"] for item in batch],
    }
