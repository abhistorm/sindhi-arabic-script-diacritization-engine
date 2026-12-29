"""Evaluation metrics: diacritic accuracy, word exact-match, macro-F1."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .data import LABELS, LABEL_TO_INDEX, Example

PredictFn = Callable[[tuple[str, ...]], Sequence[str]]


def evaluate(examples: Sequence[Example], predict: PredictFn) -> dict:
    """Full metric bundle for one split.

    Returns character-level diacritic accuracy, word exact-match rate,
    macro-F1 over all labels, per-label precision/recall/F1/support and
    the confusion matrix (rows = gold, columns = predicted, in
    ``LABELS`` order).
    """
    if not examples:
        raise ValueError("cannot evaluate on an empty split")
    n_labels = len(LABELS)
    confusion = [[0] * n_labels for _ in range(n_labels)]
    correct_chars = 0
    total_chars = 0
    exact_words = 0
    for ex in examples:
        predicted = list(predict(ex.chars))
        if len(predicted) != len(ex.labels):
            raise ValueError(
                f"prediction length {len(predicted)} != gold {len(ex.labels)}"
            )
        if tuple(predicted) == ex.labels:
            exact_words += 1
        for gold, pred in zip(ex.labels, predicted):
            confusion[LABEL_TO_INDEX[gold]][LABEL_TO_INDEX[pred]] += 1
            total_chars += 1
            correct_chars += int(gold == pred)

    per_label: dict[str, dict[str, float]] = {}
    f1_sum = 0.0
    for i, label in enumerate(LABELS):
        tp = confusion[i][i]
        support = sum(confusion[i])
        predicted_total = sum(confusion[r][i] for r in range(n_labels))
        precision = tp / predicted_total if predicted_total else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1_sum += f1
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    return {
        "n_words": len(examples),
        "n_chars": total_chars,
        "diacritic_accuracy": correct_chars / total_chars,
        "word_exact_match": exact_words / len(examples),
        "macro_f1": f1_sum / n_labels,
        "per_label": per_label,
        "confusion_matrix": confusion,
        "labels": list(LABELS),
    }


def summarise(metrics: dict) -> dict[str, float]:
    """Headline numbers only (for compact tables / results.json)."""
    return {
        "diacritic_accuracy": metrics["diacritic_accuracy"],
        "word_exact_match": metrics["word_exact_match"],
        "macro_f1": metrics["macro_f1"],
    }
