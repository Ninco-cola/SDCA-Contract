from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import ManifestGraphDataset, collate_manifest_graphs
from src.metrics import aggregate_source_predictions, classification_metrics
from src.model import R1Model
from src.single_modality import CodeBERTOnlyModel, TransformerConvOnlyModel


DEFAULT_CONFIG = ROOT / "configs/main.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def set_seed(seed: int, deterministic: bool) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_model(
    config: dict[str, Any],
    model_kind: str,
    ablation: str,
    fusion: str,
) -> nn.Module:
    if model_kind == "full":
        return R1Model(
            config,
            ablation=ablation,
            fusion_strategy=fusion,
        )
    if model_kind == "codebert":
        return CodeBERTOnlyModel(config)
    if model_kind == "transformerconv":
        return TransformerConvOnlyModel(config)
    raise ValueError(f"Unknown model kind: {model_kind}")


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    model.eval()
    labels: list[int] = []
    predictions: list[int] = []
    source_ids: list[str] = []
    graph_ids: list[str] = []
    logits_rows: list[list[float]] = []
    losses: list[float] = []

    with torch.inference_mode():
        for batch in loader:
            graph_batch = batch["batch"].to(device)
            batch_labels = batch["labels"].to(device)
            text_embeddings = batch["text_embs"]
            if text_embeddings is not None:
                text_embeddings = text_embeddings.to(device)
            logits = model(graph_batch, text_embeddings, device)
            losses.append(float(criterion(logits, batch_labels).detach()))
            labels.extend(batch_labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            logits_rows.extend(logits.cpu().tolist())
            source_ids.extend(batch["source_ids"])
            graph_ids.extend(batch["graph_ids"])

    graph_metrics = classification_metrics(labels, predictions, class_names)
    graph_metrics["loss"] = round(
        sum(losses) / max(len(losses), 1),
        6,
    )
    source_labels, source_predictions, aggregate_ids, _ = (
        aggregate_source_predictions(source_ids, labels, logits_rows)
    )
    source_metrics = classification_metrics(
        source_labels,
        source_predictions,
        class_names,
    )
    source_metrics["source_count"] = len(aggregate_ids)
    rows = [
        {
            "graph_id": graph_id,
            "source_id": source_id,
            "label": label,
            "prediction": prediction,
            "logits": json.dumps(logits),
        }
        for graph_id, source_id, label, prediction, logits in zip(
            graph_ids,
            source_ids,
            labels,
            predictions,
            logits_rows,
        )
    ]
    return graph_metrics, source_metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train one SDCA-Contract experiment and select by validation Macro-F1."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-group", default="main")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--model",
        choices=("full", "codebert", "transformerconv"),
        default="full",
    )
    parser.add_argument(
        "--ablation",
        choices=("none", "no_gat", "no_codebert"),
        default="none",
    )
    parser.add_argument(
        "--fusion",
        choices=("sdca", "gated", "max", "crossatt"),
        default="sdca",
    )
    parser.add_argument("--embedding-path", type=Path, default=None)
    parser.add_argument("--encoder-name", default="codebert")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    artifact_dir = resolve_path(str(config["data_artifacts"]))
    graph_manifest = artifact_dir / "graph_manifest.csv"
    split_manifest = artifact_dir / "split_manifest.csv"
    embedding_path = (
        resolve_path(args.embedding_path)
        if args.embedding_path is not None
        else resolve_path(str(config["embedding_path"]))
    )
    if args.model == "transformerconv":
        embedding_path = None
    if embedding_path is not None and not embedding_path.is_file():
        raise FileNotFoundError(embedding_path)
    if not graph_manifest.is_file() or not split_manifest.is_file():
        raise FileNotFoundError("Run scripts/prepare_manifest.py first")

    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir is not None
        else resolve_path(str(config["output_dir"]))
        / args.run_group
        / f"seed{args.seed}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = args.epochs or int(config["epochs"])
    set_seed(args.seed, bool(config["deterministic"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = ManifestGraphDataset(
        graph_manifest,
        "train",
        embedding_path,
        ROOT,
    )
    val_dataset = ManifestGraphDataset(
        graph_manifest,
        "val",
        embedding_path,
        ROOT,
    )
    loader_options = {
        "batch_size": int(config["batch_size"]),
        "collate_fn": collate_manifest_graphs,
        "num_workers": int(config["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model = make_model(
        config,
        args.model,
        args.ablation,
        args.fusion,
    ).to(device)
    class_counts = torch.tensor(
        [
            train_dataset.labels.count(class_id)
            for class_id in range(int(config["num_classes"]))
        ],
        dtype=torch.float32,
        device=device,
    )
    class_weights = class_counts.sum() / (
        class_counts * int(config["num_classes"])
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=10,
    )

    metadata = {
        "seed": args.seed,
        "epochs": epochs,
        "model_kind": args.model,
        "ablation": args.ablation,
        "fusion_strategy": args.fusion,
        "encoder_name": args.encoder_name,
        "embedding_path": (
            embedding_path.relative_to(ROOT).as_posix()
            if embedding_path is not None and embedding_path.is_relative_to(ROOT)
            else str(embedding_path)
            if embedding_path is not None
            else None
        ),
        "manifest_sha256": sha256_file(split_manifest),
        "embedding_sha256": (
            sha256_file(embedding_path)
            if embedding_path is not None
            else None
        ),
        "config_sha256": sha256_file(config_path),
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "train_graphs": len(train_dataset),
        "val_graphs": len(val_dataset),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    history_path = output_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"]
        )

    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total_loss = 0.0
        for batch_index, batch in enumerate(train_loader, 1):
            graph_batch = batch["batch"].to(device)
            labels = batch["labels"].to(device)
            text_embeddings = batch["text_embs"]
            if text_embeddings is not None:
                text_embeddings = text_embeddings.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(graph_batch, text_embeddings, device)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config["grad_clip"]),
            )
            optimizer.step()
            total_loss += float(loss.detach())
            if batch_index % 50 == 0:
                print(
                    f"epoch {epoch} batch {batch_index}/{len(train_loader)} "
                    f"loss={total_loss / batch_index:.4f}"
                )

        val_metrics, val_source_metrics, val_predictions = evaluate(
            model,
            val_loader,
            criterion,
            device,
            config["class_names"],
        )
        val_f1 = float(val_metrics["macro_f1"])
        scheduler.step(val_f1)
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                [
                    epoch,
                    round(total_loss / max(len(train_loader), 1), 6),
                    val_metrics["loss"],
                    val_metrics["accuracy"],
                    val_metrics["macro_f1"],
                ]
            )
        print(
            f"epoch {epoch}/{epochs} [{time.time() - started:.0f}s] "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "metadata": metadata,
                },
                output_dir / "best_model.pt",
            )
            (output_dir / "metrics_val.json").write_text(
                json.dumps(
                    {
                        "graph_level": val_metrics,
                        "source_level": val_source_metrics,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            with (output_dir / "predictions_val.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "graph_id",
                        "source_id",
                        "label",
                        "prediction",
                        "logits",
                    ],
                )
                writer.writeheader()
                writer.writerows(val_predictions)

    print(f"Best validation Macro-F1: {best_f1:.6f}")
    print(f"Run directory: {output_dir}")


if __name__ == "__main__":
    main()
