"""Charts generated from actual experiment results (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SPLIT_TITLES = {
    "seen": "Seen\n(root+template)",
    "unseen_root": "Unseen root",
    "unseen_template": "Unseen template",
    "unseen_combination": "Unseen combination\n(root+template)",
}
MODEL_TITLES = {
    "structured_perceptron": "Structured averaged perceptron",
    "dictionary_baseline": "Dictionary baseline",
    "most_frequent_baseline": "Most-frequent baseline",
}


def plot_accuracy_by_split(results: dict, out_path: Path) -> Path:
    """Grouped bars: diacritic accuracy per split, model vs baselines."""
    splits = list(SPLIT_TITLES)
    models = list(MODEL_TITLES)
    x = np.arange(len(splits))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for j, model in enumerate(models):
        values = [
            results["splits"][split][model]["diacritic_accuracy"] * 100
            for split in splits
        ]
        bars = ax.bar(x + (j - 1) * width, values, width, label=MODEL_TITLES[model])
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.1f}",
                (bar.get_x() + bar.get_width() / 2, value),
                ha="center", va="bottom", fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_TITLES[s] for s in splits])
    ax.set_ylabel("Diacritic accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Diacritic accuracy by split (synthetic data)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_per_label_f1(results: dict, out_path: Path) -> Path:
    """Per-label F1 of the perceptron on the hardest split."""
    per_label = results["unseen_combination_detail"]["per_label"]
    labels = list(per_label)
    f1 = [per_label[label]["f1"] * 100 for label in labels]
    support = [per_label[label]["support"] for label in labels]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(labels, f1, color="#2a7f62")
    for bar, value, sup in zip(bars, f1, support):
        ax.annotate(
            f"{value:.1f}\n(n={sup})",
            (bar.get_x() + bar.get_width() / 2, value),
            ha="center", va="bottom", fontsize=8,
        )
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(0, 115)
    ax.set_title(
        "Per-label F1, structured perceptron, unseen-combination split"
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_confusion(results: dict, out_path: Path) -> Path:
    """Row-normalised confusion matrix on the unseen-combination split."""
    detail = results["unseen_combination_detail"]
    labels = detail["labels"]
    matrix = np.array(detail["confusion_matrix"], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(
        matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0
    )
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    image = ax.imshow(normalised, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Gold label")
    ax.set_title("Confusion matrix (row %), unseen-combination split")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j] > 0:
                ax.text(
                    j, i, f"{normalised[i, j] * 100:.0f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if normalised[i, j] > 0.55 else "black",
                )
    fig.colorbar(image, ax=ax, shrink=0.85, label="Row fraction")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def make_all_plots(results: dict, images_dir: Path) -> list[Path]:
    images_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_accuracy_by_split(results, images_dir / "accuracy_by_split.png"),
        plot_per_label_f1(results, images_dir / "per_label_f1.png"),
        plot_confusion(results, images_dir / "confusion_matrix.png"),
    ]
