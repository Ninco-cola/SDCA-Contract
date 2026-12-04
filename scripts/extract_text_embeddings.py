from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache frozen text-encoder [CLS] embeddings by source ID."
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=ROOT / "data/artifacts/split_manifest.csv",
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not args.split_manifest.is_file():
        raise FileNotFoundError(args.split_manifest)

    with args.split_manifest.open("r", newline="", encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["source_id"])
    if not rows:
        raise ValueError("The split manifest is empty")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(".json")
    manifest_hash = sha256_file(args.split_manifest)
    if not args.force and args.output.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("split_manifest_sha256") == manifest_hash:
            print(f"Embedding cache is current: {args.output}")
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    )
    model = AutoModel.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()

    embeddings: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            texts = [
                (args.dataset_root / row["source_id"]).read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
                for row in batch_rows
            ]
            tokenized = tokenizer(
                texts,
                max_length=args.max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            tokenized = {
                key: value.to(device) for key, value in tokenized.items()
            }
            output = model(**tokenized)
            cls_embeddings = output.last_hidden_state[:, 0, :].float().cpu()
            for row, embedding in zip(batch_rows, cls_embeddings):
                embeddings[row["source_id"]] = embedding.clone()
            print(
                f"Encoded {min(start + args.batch_size, len(rows))}/{len(rows)}"
            )

    payload = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "dimension": int(next(iter(embeddings.values())).numel()),
        "split_manifest_sha256": manifest_hash,
        "embeddings": embeddings,
    }
    torch.save(payload, args.output)
    metadata = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "dimension": payload["dimension"],
        "source_count": len(embeddings),
        "split_manifest_sha256": manifest_hash,
        "embedding_sha256": sha256_file(args.output),
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
