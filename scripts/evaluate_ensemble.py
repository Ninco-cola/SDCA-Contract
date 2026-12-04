from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import ManifestGraphDataset, collate_manifest_graphs
from src.metrics import aggregate_source_predictions, classification_metrics
from src.model import R1Model
from src.single_modality import CodeBERTOnlyModel, TransformerConvOnlyModel


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(array.mean()), 6),
        "std": (
            round(float(array.std(ddof=1)), 6)
            if array.size > 1
            else 0.0
        ),
    }


def make_model(config: dict[str, Any], metadata: dict[str, Any]) -> torch.nn.Module:
    model_kind = metadata["model_kind"]
    if model_kind == "full":
        return R1Model(
            config,
            ablation=metadata["ablation"],
            fusion_strategy=metadata["fusion_strategy"],
        )
    if model_kind == "codebert":
        return CodeBERTOnlyModel(config)
    if model_kind == "transformerconv":
        return TransformerConvOnlyModel(config)
    raise ValueError(f"Unknown model kind: {model_kind}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a five-seed run group and aggregate logits per source."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/main.json")
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output_path = resolve_path(args.output)
    if output_path.exists():
        raise FileExistsError(output_path)

    config = json.loads(resolve_path(args.config).read_text(encoding="utf-8"))
    runs_dir = resolve_path(args.runs_dir)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    run_dirs = {
        seed: runs_dir / f"seed{seed}"
        for seed in seeds
    }
    missing = [str(path) for path in run_dirs.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing run directories: {missing}")

    metadata_by_seed = {
        seed: json.loads(
            (run_dir / "run_metadata.json").read_text(encoding="utf-8")
        )
        for seed, run_dir in run_dirs.items()
    }
    protocol_fields = (
        "model_kind",
        "ablation",
        "fusion_strategy",
        "encoder_name",
        "embedding_path",
        "manifest_sha256",
        "config_sha256",
    )
    reference = metadata_by_seed[seeds[0]]
    for seed, metadata in metadata_by_seed.items():
        mismatches = {
            field: (reference.get(field), metadata.get(field))
            for field in protocol_fields
            if reference.get(field) != metadata.get(field)
        }
        if mismatches:
            raise ValueError(f"Seed {seed} protocol mismatch: {mismatches}")

    artifact_dir = resolve_path(str(config["data_artifacts"]))
    graph_manifest = artifact_dir / "graph_manifest.csv"
    embedding_value = reference.get("embedding_path")
    embedding_path = (
        resolve_path(embedding_value)
        if embedding_value is not None
        else None
    )
    dataset = ManifestGraphDataset(
        graph_manifest,
        args.split,
        embedding_path,
        ROOT,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        collate_fn=collate_manifest_graphs,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: dict[int, torch.nn.Module] = {}
    for seed, run_dir in run_dirs.items():
        checkpoint = torch.load(
            run_dir / "best_model.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = make_model(config, metadata_by_seed[seed])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        models[seed] = model

    labels: list[int] = []
    source_ids: list[str] = []
    graph_ids: list[str] = []
    seed_logits: dict[int, list[list[float]]] = {seed: [] for seed in seeds}
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, 1):
            graph_batch = batch["batch"].to(device)
            text_embeddings = batch["text_embs"]
            if text_embeddings is not None:
                text_embeddings = text_embeddings.to(device)
            for seed in seeds:
                seed_logits[seed].extend(
                    models[seed](graph_batch, text_embeddings, device)
                    .cpu()
                    .tolist()
                )
            labels.extend(batch["labels"].tolist())
            source_ids.extend(batch["source_ids"])
            graph_ids.extend(batch["graph_ids"])
            if batch_index % 10 == 0 or batch_index == len(loader):
                print(f"batches {batch_index}/{len(loader)}")

    class_names = config["class_names"]
    stacked = np.stack(
        [np.asarray(seed_logits[seed], dtype=np.float32) for seed in seeds],
        axis=1,
    )
    ensemble_logits = stacked.mean(axis=1)
    ensemble_predictions = ensemble_logits.argmax(axis=1).tolist()
    graph_metrics = classification_metrics(
        labels,
        ensemble_predictions,
        class_names,
    )

    source_labels, source_predictions, aggregate_ids, inconsistent = (
        aggregate_source_predictions(
            source_ids,
            labels,
            ensemble_logits.tolist(),
        )
    )
    if inconsistent:
        raise ValueError(f"Inconsistent source labels: {inconsistent}")
    source_metrics = classification_metrics(
        source_labels,
        source_predictions,
        class_names,
    )
    source_metrics["source_count"] = len(aggregate_ids)

    per_seed: dict[str, dict[str, dict[str, object]]] = {}
    for index, seed in enumerate(seeds):
        logits = stacked[:, index, :]
        graph = classification_metrics(
            labels,
            logits.argmax(axis=1).tolist(),
            class_names,
        )
        source_labels_seed, source_predictions_seed, source_ids_seed, _ = (
            aggregate_source_predictions(
                source_ids,
                labels,
                logits.tolist(),
            )
        )
        source = classification_metrics(
            source_labels_seed,
            source_predictions_seed,
            class_names,
        )
        source["source_count"] = len(source_ids_seed)
        per_seed[str(seed)] = {
            "graph_level": graph,
            "source_level": source,
        }

    seed_aggregate = {
        "seed_count": len(seeds),
        "graph_level": {
            field: mean_std(
                [
                    float(per_seed[str(seed)]["graph_level"][field])
                    for seed in seeds
                ]
            )
            for field in ("accuracy", "macro_f1", "weighted_f1")
        },
        "source_level": {
            field: mean_std(
                [
                    float(per_seed[str(seed)]["source_level"][field])
                    for seed in seeds
                ]
            )
            for field in ("accuracy", "macro_f1", "weighted_f1")
        },
    }
    summary = {
        "split": args.split,
        "model_kind": reference["model_kind"],
        "ablation": reference["ablation"],
        "fusion_strategy": reference["fusion_strategy"],
        "encoder_name": reference["encoder_name"],
        "seeds": seeds,
        "ensemble_rule": "arithmetic mean of seed logits per graph",
        "graph_count": len(labels),
        "source_count": len(aggregate_ids),
        "graph_level": graph_metrics,
        "source_level": source_metrics,
        "per_seed": per_seed,
        "seed_aggregate": seed_aggregate,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    predictions_path = output_path.with_name(
        output_path.stem + "_predictions.csv"
    )
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["graph_id", "source_id", "label", "prediction", "ensemble_logits"]
        )
        for row in zip(
            graph_ids,
            source_ids,
            labels,
            ensemble_predictions,
            ensemble_logits.tolist(),
        ):
            graph_id, source_id, label, prediction, logits = row
            writer.writerow(
                [graph_id, source_id, label, prediction, json.dumps(logits)]
            )

    print(
        f"source accuracy={source_metrics['accuracy']:.6f}, "
        f"macro-F1={source_metrics['macro_f1']:.6f}"
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
