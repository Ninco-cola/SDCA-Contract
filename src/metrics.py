from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(
    labels: list[int],
    predictions: list[int],
    class_names: list[str],
) -> dict[str, object]:
    labels_array = np.asarray(labels)
    predictions_array = np.asarray(predictions)
    per_class = {}
    for class_id, class_name in enumerate(class_names):
        true_positive = int(
            np.sum((labels_array == class_id) & (predictions_array == class_id))
        )
        false_positive = int(
            np.sum((labels_array != class_id) & (predictions_array == class_id))
        )
        false_negative = int(
            np.sum((labels_array == class_id) & (predictions_array != class_id))
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[class_name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": true_positive + false_negative,
        }

    return {
        "sample_count": len(labels),
        "accuracy": round(float(accuracy_score(labels, predictions)), 6),
        "macro_f1": round(
            float(f1_score(labels, predictions, average="macro", zero_division=0)),
            6,
        ),
        "weighted_f1": round(
            float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            6,
        ),
        "macro_precision": round(
            float(precision_score(labels, predictions, average="macro", zero_division=0)),
            6,
        ),
        "macro_recall": round(
            float(recall_score(labels, predictions, average="macro", zero_division=0)),
            6,
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=list(range(len(class_names))),
        ).tolist(),
    }


def aggregate_source_predictions(
    source_ids: list[str],
    labels: list[int],
    logits: list[list[float]],
) -> tuple[list[int], list[int], list[str], dict[str, int]]:
    grouped: dict[str, list[np.ndarray]] = {}
    grouped_labels: dict[str, set[int]] = {}
    for source_id, label, row_logits in zip(source_ids, labels, logits):
        grouped.setdefault(source_id, []).append(np.asarray(row_logits, dtype=np.float64))
        grouped_labels.setdefault(source_id, set()).add(label)

    inconsistent = {
        source_id: sorted(values)
        for source_id, values in grouped_labels.items()
        if len(values) != 1
    }
    if inconsistent:
        raise ValueError(
            f"Sources with inconsistent labels: {list(inconsistent.items())[:5]}"
        )

    aggregate_labels: list[int] = []
    aggregate_predictions: list[int] = []
    aggregate_ids: list[str] = []
    for source_id in sorted(grouped):
        mean_logits = np.mean(np.stack(grouped[source_id]), axis=0)
        aggregate_ids.append(source_id)
        aggregate_labels.append(next(iter(grouped_labels[source_id])))
        aggregate_predictions.append(int(np.argmax(mean_logits)))

    return aggregate_labels, aggregate_predictions, aggregate_ids, inconsistent


def source_support(source_ids: list[str], labels: list[int]) -> dict[int, int]:
    del source_ids
    return dict(Counter(labels))
