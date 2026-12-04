from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.seg import CATEGORY_LABELS, build_contract_graph, prepare_solidity_source


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build semantic-enhanced graph objects from Solidity files."
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--graph-root", type=Path, default=ROOT / "data/graphs")
    args = parser.parse_args()

    try:
        from slither import Slither
    except ImportError as error:
        raise SystemExit(
            "Slither is required for SEG construction: pip install slither-analyzer"
        ) from error

    source_files = []
    for category in sorted(CATEGORY_LABELS):
        category_path = args.dataset_root / category
        if category_path.is_dir():
            source_files.extend(sorted(category_path.glob("*.sol")))

    if not source_files:
        raise SystemExit(f"No Solidity files found under {args.dataset_root}")

    built = failed = graphs = 0
    for source_path in source_files:
        category = source_path.parent.name
        label_id = CATEGORY_LABELS[category]
        version, temporary_path = prepare_solidity_source(source_path)
        del version
        try:
            contracts = Slither(str(temporary_path)).contracts
            output_dir = args.graph_root / category
            output_dir.mkdir(parents=True, exist_ok=True)
            used_names: set[str] = set()
            for index, contract in enumerate(contracts, 1):
                graph = build_contract_graph(contract, label_id, source_path.name)
                if graph is None:
                    continue
                safe_contract = (
                    contract.name.replace(" ", "_").replace("/", "_")
                    or f"contract_{index}"
                )
                if safe_contract in used_names:
                    safe_contract = f"{safe_contract}_{index}"
                used_names.add(safe_contract)
                output_path = (
                    output_dir / f"{source_path.stem}__{safe_contract}.pt"
                )
                torch.save(graph, output_path)
                graphs += 1
            built += 1
        except Exception as error:
            failed += 1
            print(f"[skip] {source_path.name}: {error}")
        finally:
            temporary_path.unlink(missing_ok=True)

    print(f"Built graphs for {built} source files ({graphs} graph instances).")
    print(f"Failed or skipped: {failed}")


if __name__ == "__main__":
    main()
