"""End-to-end experiment: generate, train, evaluate, save results + charts.

All data is synthetic (see ``data.py``).  Every number written to
``results/results.json`` comes from this actual run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .baselines import DictionaryBaseline, MostFrequentBaseline
from .data import HELD_OUT_TEMPLATES, TRAIN_TEMPLATES, build_dataset
from .features import local_only_features
from .metrics import evaluate, summarise
from .model import StructuredAveragedPerceptron
from .visualization import make_all_plots

ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    "seed": 42,
    "n_train": 6000,
    "n_test_per_split": 1200,
    "n_train_roots": 400,
    "n_test_roots": 400,
    "epochs": 10,
}


def run_experiment(
    config: dict | None = None,
    results_dir: Path | None = None,
    images_dir: Path | None = None,
    write_outputs: bool = True,
) -> dict:
    cfg = {**CONFIG, **(config or {})}
    started = time.perf_counter()
    dataset = build_dataset(
        seed=cfg["seed"],
        n_train=cfg["n_train"],
        n_test_per_split=cfg["n_test_per_split"],
        n_train_roots=cfg["n_train_roots"],
        n_test_roots=cfg["n_test_roots"],
    )

    perceptron = StructuredAveragedPerceptron().fit(
        dataset.train, epochs=cfg["epochs"], seed=cfg["seed"]
    )
    no_transitions = StructuredAveragedPerceptron(use_transitions=False).fit(
        dataset.train, epochs=cfg["epochs"], seed=cfg["seed"]
    )
    exact_transitions = StructuredAveragedPerceptron(
        transition_mode="exact"
    ).fit(dataset.train, epochs=cfg["epochs"], seed=cfg["seed"])
    local_only = StructuredAveragedPerceptron(
        feature_fn=local_only_features
    ).fit(dataset.train, epochs=cfg["epochs"], seed=cfg["seed"])
    dictionary = DictionaryBaseline().fit(dataset.train)
    most_frequent = MostFrequentBaseline().fit(dataset.train)

    predictors = {
        "structured_perceptron": perceptron.predict,
        "dictionary_baseline": dictionary.predict,
        "most_frequent_baseline": most_frequent.predict,
    }
    splits: dict[str, dict] = {}
    full_metrics: dict[str, dict] = {}
    for split_name, examples in dataset.splits().items():
        splits[split_name] = {}
        for model_name, predict in predictors.items():
            metrics = evaluate(examples, predict)
            splits[split_name][model_name] = summarise(metrics)
            if model_name == "structured_perceptron":
                full_metrics[split_name] = metrics

    ablations = {}
    for name, model in (
        ("no_transitions", no_transitions),
        ("exact_label_transitions", exact_transitions),
        ("local_features_only", local_only),
    ):
        ablations[name] = {
            split_name: summarise(evaluate(examples, model.predict))
            for split_name, examples in dataset.splits().items()
        }

    results = {
        "data_note": (
            "Fully synthetic generative grammar; NOT real Sindhi corpus "
            "data. See README 'Synthetic grammar' section."
        ),
        "config": cfg,
        "train_templates": [list(t) for t in TRAIN_TEMPLATES],
        "held_out_templates": [list(t) for t in HELD_OUT_TEMPLATES],
        "dictionary_size": dictionary.dictionary_size,
        "most_frequent_label": most_frequent.label,
        "perceptron_n_features": perceptron.n_features,
        "training_history": perceptron.training_history,
        "splits": splits,
        "ablations": ablations,
        "unseen_combination_detail": {
            "per_label": full_metrics["unseen_combination"]["per_label"],
            "confusion_matrix": full_metrics["unseen_combination"][
                "confusion_matrix"
            ],
            "labels": full_metrics["unseen_combination"]["labels"],
        },
        "runtime_seconds": round(time.perf_counter() - started, 2),
    }

    if write_outputs:
        results_dir = results_dir or (ROOT / "results")
        images_dir = images_dir or (ROOT / "docs" / "images")
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        make_all_plots(results, images_dir)
    return results


def format_report(results: dict) -> str:
    lines = [
        "Split                Model                       Acc%   Exact%  MacroF1",
        "-" * 78,
    ]
    for split_name, models in results["splits"].items():
        for model_name, m in models.items():
            lines.append(
                f"{split_name:<20} {model_name:<27} "
                f"{m['diacritic_accuracy'] * 100:6.2f} "
                f"{m['word_exact_match'] * 100:7.2f} "
                f"{m['macro_f1']:.4f}"
            )
    lines.append("")
    lines.append("Ablations (unseen_combination split):")
    for name, per_split in results["ablations"].items():
        m = per_split["unseen_combination"]
        lines.append(
            f"  {name:<22} acc {m['diacritic_accuracy'] * 100:.2f}%  "
            f"exact {m['word_exact_match'] * 100:.2f}%  "
            f"macro-F1 {m['macro_f1']:.4f}"
        )
    lines.append(f"\nRuntime: {results['runtime_seconds']}s (synthetic data)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run_experiment()))
