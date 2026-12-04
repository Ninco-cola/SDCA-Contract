from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.seg import CATEGORY_LABELS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def split_counts(
    size: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int, int]:
    if size < 3:
        raise ValueError(f"Category has only {size} usable sources")
    train = max(1, int(size * train_ratio))
    val = max(1, int(size * val_ratio))
    if train + val >= size:
        train, val = size - 2, 1
    return train, val, size - train - val


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the source-level split and graph manifest."
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--graph-root", type=Path, default=ROOT / "data/graphs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/artifacts")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-9:
        raise SystemExit("Train, validation and test ratios must sum to 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_rows: list[dict[str, Any]] = []
    source_by_id: dict[str, dict[str, Any]] = {}

    for category in sorted(CATEGORY_LABELS):
        category_path = args.dataset_root / category
        if not category_path.is_dir():
            continue
        for source_path in sorted(category_path.glob("*.sol")):
            source_id = f"{category}/{source_path.name}"
            row = {
                "source_id": source_id,
                "category": category,
                "label_id": CATEGORY_LABELS[category],
                "source_name": source_path.name,
                "relative_path": source_path.relative_to(args.dataset_root).as_posix(),
                "size_bytes": source_path.stat().st_size,
                "content_hash": sha256_file(source_path),
                "graph_count": 0,
            }
            source_rows.append(row)
            source_by_id[source_id] = row

    graph_rows: list[dict[str, Any]] = []
    graphs_by_source: dict[str, list[Path]] = defaultdict(list)
    mapping_errors: list[dict[str, str]] = []
    for category in sorted(CATEGORY_LABELS):
        category_path = args.graph_root / category
        if not category_path.is_dir():
            continue
        for graph_path in sorted(category_path.glob("*.pt")):
            source_stem, separator, contract_name = graph_path.stem.rpartition("__")
            source_name = f"{source_stem}.sol"
            source_id = f"{category}/{source_name}"
            graphs_by_source[source_id].append(graph_path)
            row = {
                "graph_path": display_path(graph_path),
                "category": category,
                "label_id": CATEGORY_LABELS[category],
                "source_name": source_name,
                "source_id": source_id,
                "contract_name": contract_name if separator else "",
                "graph_size_bytes": graph_path.stat().st_size,
                "graph_sha256": sha256_file(graph_path),
                "source_content_hash": "",
                "canonical_source_id": "",
                "split": "",
                "status": "",
            }
            if source_id not in source_by_id:
                row["status"] = "missing_source"
                mapping_errors.append(
                    {
                        "graph_path": row["graph_path"],
                        "source_id": source_id,
                        "reason": "No matching Solidity source file",
                    }
                )
            graph_rows.append(row)

    for source_id, graph_paths in graphs_by_source.items():
        if source_id in source_by_id:
            source_by_id[source_id]["graph_count"] = len(graph_paths)

    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        by_hash[row["content_hash"]].append(row)

    canonical_by_hash: dict[str, dict[str, Any]] = {}
    duplicate_alias_rows: list[dict[str, Any]] = []
    for content_hash, rows in by_hash.items():
        graph_backed = [row for row in rows if int(row["graph_count"]) > 0]
        categories = {row["category"] for row in rows}
        if len(rows) > 1 and len(categories) > 1:
            raise RuntimeError(
                "Byte-identical sources appear under different labels: "
                + content_hash
            )
        if not graph_backed:
            continue
        canonical = sorted(graph_backed, key=lambda row: row["source_id"])[0]
        canonical_by_hash[content_hash] = canonical
        for row in rows:
            if row["source_id"] == canonical["source_id"]:
                continue
            duplicate_alias_rows.append(
                {
                    "content_hash": content_hash,
                    "canonical_source_id": canonical["source_id"],
                    "alias_source_id": row["source_id"],
                }
            )

    split_by_source: dict[str, str] = {}
    for category in sorted(CATEGORY_LABELS):
        rows = sorted(
            (
                row
                for row in canonical_by_hash.values()
                if row["category"] == category
            ),
            key=lambda row: row["source_id"],
        )
        if not rows:
            continue
        random.Random(
            args.split_seed + CATEGORY_LABELS[category] * 1009
        ).shuffle(rows)
        train_count, val_count, _ = split_counts(
            len(rows),
            args.train_ratio,
            args.val_ratio,
        )
        for index, row in enumerate(rows):
            if index < train_count:
                split_by_source[row["source_id"]] = "train"
            elif index < train_count + val_count:
                split_by_source[row["source_id"]] = "val"
            else:
                split_by_source[row["source_id"]] = "test"

    canonical_ids = {
        row["source_id"] for row in canonical_by_hash.values()
    }
    for row in source_rows:
        row["is_canonical"] = row["source_id"] in canonical_ids
        row["split"] = split_by_source.get(row["source_id"], "")
        if row["is_canonical"]:
            row["status"] = "canonical_used"
        elif row["content_hash"] in canonical_by_hash:
            row["status"] = "excluded_duplicate_alias"
        elif int(row["graph_count"]) == 0:
            row["status"] = "no_graph"
        else:
            row["status"] = "excluded_unresolved"

    for row in graph_rows:
        source = source_by_id.get(row["source_id"])
        if source is None:
            continue
        canonical = canonical_by_hash.get(source["content_hash"])
        row["source_content_hash"] = source["content_hash"]
        row["canonical_source_id"] = (
            canonical["source_id"] if canonical is not None else ""
        )
        if canonical and row["source_id"] == canonical["source_id"]:
            row["split"] = source["split"]
            row["status"] = "included"
        elif canonical:
            row["status"] = "excluded_duplicate_alias"

    split_rows = [row for row in source_rows if row["is_canonical"]]
    source_fields = [
        "source_id",
        "category",
        "label_id",
        "source_name",
        "relative_path",
        "size_bytes",
        "content_hash",
        "graph_count",
        "split",
    ]
    graph_fields = [
        "graph_path",
        "category",
        "label_id",
        "source_name",
        "source_id",
        "contract_name",
        "graph_size_bytes",
        "graph_sha256",
        "source_content_hash",
        "canonical_source_id",
        "split",
        "status",
    ]
    write_csv(
        args.output_dir / "sources_all.csv",
        source_fields + ["is_canonical", "status"],
        source_rows,
    )
    write_csv(args.output_dir / "split_manifest.csv", source_fields, split_rows)
    write_csv(
        args.output_dir / "graph_manifest.csv",
        graph_fields,
        graph_rows,
    )
    write_csv(
        args.output_dir / "duplicate_aliases.csv",
        ["content_hash", "canonical_source_id", "alias_source_id"],
        duplicate_alias_rows,
    )
    write_csv(
        args.output_dir / "parse_failures.csv",
        source_fields + ["is_canonical", "status"],
        [row for row in source_rows if int(row["graph_count"]) == 0],
    )
    write_csv(
        args.output_dir / "graph_mapping_errors.csv",
        ["graph_path", "source_id", "reason"],
        mapping_errors,
    )

    summary_rows = []
    for category in sorted(CATEGORY_LABELS):
        for split in ("train", "val", "test"):
            selected = [
                row
                for row in split_rows
                if row["category"] == category and row["split"] == split
            ]
            summary_rows.append(
                {
                    "category": category,
                    "label_id": CATEGORY_LABELS[category],
                    "split": split,
                    "source_count": len(selected),
                    "graph_count": sum(
                        int(row["graph_count"]) for row in selected
                    ),
                }
            )
    write_csv(
        args.output_dir / "split_summary.csv",
        ["category", "label_id", "split", "source_count", "graph_count"],
        summary_rows,
    )

    split_hashes = defaultdict(set)
    for row in split_rows:
        split_hashes[row["split"]].add(row["content_hash"])
    overlaps = {
        "train-val": split_hashes["train"] & split_hashes["val"],
        "train-test": split_hashes["train"] & split_hashes["test"],
        "val-test": split_hashes["val"] & split_hashes["test"],
    }
    if any(overlaps.values()):
        raise RuntimeError("Source overlap detected across splits")

    report = {
        "source_files_total": len(source_rows),
        "unique_content_hashes": len(by_hash),
        "canonical_sources_used": len(split_rows),
        "graph_files_total": len(graph_rows),
        "included_graph_files": sum(
            row["status"] == "included" for row in graph_rows
        ),
        "split_source_sizes": {
            split: sum(row["split"] == split for row in split_rows)
            for split in ("train", "val", "test")
        },
        "split_graph_sizes": {
            split: sum(
                int(row["graph_count"])
                for row in split_rows
                if row["split"] == split
            )
            for split in ("train", "val", "test")
        },
    }
    (args.output_dir / "manifest_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
