from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


CATEGORY_LABELS = {
    "0_RE_ENTRANCE": 0,
    "1_INTEGER_OVERFLOW_UNDERFLOW": 1,
    "2_TIMESTAMP_DEPENDENCY": 2,
    "3_Unhandled_Exceptions": 3,
    "4_Unchecked_Send": 4,
    "5_TX_ORIGIN": 5,
    "6_TOD": 6,
    "7_No_Vulnerability": 7,
}

NODE_TYPE_MAP = {
    "CONTRACT": 0,
    "FUNCTION": 1,
    "STATE_VAR": 2,
    "EVENT": 3,
    "MODIFIER": 4,
}

EDGE_TYPE_MAP = {
    "CONTAINS": 0,
    "INTERNAL_CALL": 1,
    "EXTERNAL_CALL": 2,
    "STATE_VAR_READ": 3,
    "STATE_VAR_WRITE": 4,
    "EVENT_EMIT": 5,
    "MODIFIER_APPLIES": 6,
}


def state_type_id(value_type: Any) -> int:
    text = str(value_type).lower()
    for name, type_id in (
        ("int", 1),
        ("uint", 2),
        ("bool", 3),
        ("address", 4),
        ("string", 5),
        ("mapping", 6),
        ("bytes", 7),
        ("enum", 8),
        ("struct", 9),
    ):
        if name in text:
            return type_id
    return 0


def build_contract_graph(
    contract: Any,
    label_id: int,
    filename: str,
) -> Data | None:
    nodes: list[tuple[int, str, str, float]] = [
        (NODE_TYPE_MAP["CONTRACT"], contract.name, "", 0.0)
    ]
    edges: list[tuple[int, int, int]] = []

    state_nodes: dict[str, int] = {}
    event_nodes: dict[str, int] = {}
    modifier_nodes: dict[str, int] = {}
    function_nodes: dict[str, list[int]] = {}

    for variable in contract.state_variables:
        node_id = len(nodes)
        state_nodes[variable.name] = node_id
        nodes.append(
            (
                NODE_TYPE_MAP["STATE_VAR"],
                variable.name,
                "",
                float(state_type_id(variable.type)),
            )
        )
        edges.append((0, node_id, EDGE_TYPE_MAP["CONTAINS"]))

    for event in contract.events:
        node_id = len(nodes)
        event_nodes[event.name] = node_id
        nodes.append((NODE_TYPE_MAP["EVENT"], event.name, "", 0.0))
        edges.append((0, node_id, EDGE_TYPE_MAP["CONTAINS"]))

    for modifier in contract.modifiers:
        node_id = len(nodes)
        modifier_nodes[modifier.name] = node_id
        nodes.append((NODE_TYPE_MAP["MODIFIER"], modifier.name, "", 0.0))
        edges.append((0, node_id, EDGE_TYPE_MAP["CONTAINS"]))

    for function in contract.functions:
        function_name = function.name or "(fallback)"
        function_id = len(nodes)
        function_nodes.setdefault(function_name, []).append(function_id)
        nodes.append(
            (
                NODE_TYPE_MAP["FUNCTION"],
                function_name,
                "",
                min(len(function.parameters) / 20.0, 1.0),
            )
        )
        edges.append((0, function_id, EDGE_TYPE_MAP["CONTAINS"]))

        try:
            for call in function.internal_calls:
                for target_id in function_nodes.get(call.name, []):
                    edges.append(
                        (function_id, target_id, EDGE_TYPE_MAP["INTERNAL_CALL"])
                    )
        except Exception:
            pass

        try:
            for _, called_contract in function.high_level_calls:
                if called_contract is None:
                    continue
                target_name = called_contract.name
                if target_name not in function_nodes:
                    target_id = len(nodes)
                    function_nodes[target_name] = [target_id]
                    nodes.append(
                        (NODE_TYPE_MAP["FUNCTION"], target_name, "", 0.0)
                    )
                    edges.append((0, target_id, EDGE_TYPE_MAP["CONTAINS"]))
                for target_id in function_nodes[target_name]:
                    edges.append(
                        (function_id, target_id, EDGE_TYPE_MAP["EXTERNAL_CALL"])
                    )
        except Exception:
            pass

        try:
            if function.low_level_calls:
                target_id = len(nodes)
                target_name = f"_low_level_call_{function_name}"
                nodes.append(
                    (NODE_TYPE_MAP["FUNCTION"], target_name, "", 0.0)
                )
                edges.append((0, target_id, EDGE_TYPE_MAP["CONTAINS"]))
                edges.append(
                    (function_id, target_id, EDGE_TYPE_MAP["EXTERNAL_CALL"])
                )
        except Exception:
            pass

        for variable in function.state_variables_read:
            if variable.name in state_nodes:
                edges.append(
                    (
                        function_id,
                        state_nodes[variable.name],
                        EDGE_TYPE_MAP["STATE_VAR_READ"],
                    )
                )
        for variable in function.state_variables_written:
            if variable.name in state_nodes:
                edges.append(
                    (
                        function_id,
                        state_nodes[variable.name],
                        EDGE_TYPE_MAP["STATE_VAR_WRITE"],
                    )
                )

        try:
            for call in function.solidity_calls:
                for event_name in getattr(call, "names", []):
                    if event_name in event_nodes:
                        edges.append(
                            (
                                function_id,
                                event_nodes[event_name],
                                EDGE_TYPE_MAP["EVENT_EMIT"],
                            )
                        )
        except Exception:
            pass

        for modifier in function.modifiers:
            if modifier.name in modifier_nodes:
                edges.append(
                    (
                        function_id,
                        modifier_nodes[modifier.name],
                        EDGE_TYPE_MAP["MODIFIER_APPLIES"],
                    )
                )

    if len(nodes) <= 1:
        return None

    features = []
    node_types = []
    for node_type, _, _, numeric_value in nodes:
        one_hot = [0.0] * len(NODE_TYPE_MAP)
        one_hot[node_type] = 1.0
        features.append(one_hot + [numeric_value, 0.0])
        node_types.append(node_type)

    reverse_node_map = {value: key for key, value in NODE_TYPE_MAP.items()}
    edge_index = torch.tensor(
        [[source for source, _, _ in edges], [target for _, target, _ in edges]],
        dtype=torch.long,
    )
    edge_type = torch.tensor(
        [edge_kind for _, _, edge_kind in edges],
        dtype=torch.long,
    )
    return Data(
        x=torch.tensor(features, dtype=torch.float),
        edge_index=edge_index,
        edge_type=edge_type,
        node_names=[name for _, name, _, _ in nodes],
        node_sources=[source for _, _, source, _ in nodes],
        node_types=[reverse_node_map[node_type] for node_type in node_types],
        num_nodes=len(nodes),
        label=label_id,
        contract_name=contract.name,
        filename=filename,
    )


def detect_solc_version(source: str) -> str:
    match = re.search(r"pragma\s+solidity\s+([^;]+);", source)
    if not match:
        return "0.4.25"
    pragma = match.group(1)
    if "0.6" in pragma or any(
        token in source for token in (" virtual", " override", " abstract ")
    ):
        return "0.6.12"
    if "0.5" in pragma or any(
        token in source for token in ("calldata", "address payable", " emit ")
    ):
        return "0.5.11"
    return "0.4.25"


def prepare_solidity_source(source_path: Path) -> tuple[str, Path]:
    source = source_path.read_text(encoding="utf-8", errors="ignore")
    source = re.sub(r"import\s+.*?;", "", source, flags=re.DOTALL)
    version = detect_solc_version(source)

    pragma_match = re.search(r"pragma\s+solidity\s+([^;]+);", source)
    if pragma_match and version not in pragma_match.group(1):
        source = source.replace(
            pragma_match.group(0),
            f"pragma solidity ^{version};",
            1,
        )

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".sol",
        delete=False,
        encoding="utf-8",
    ) as stream:
        stream.write(source)
        temporary_path = Path(stream.name)

    try:
        subprocess.run(
            ["solc-select", "use", version],
            check=False,
            capture_output=True,
            timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return version, temporary_path
