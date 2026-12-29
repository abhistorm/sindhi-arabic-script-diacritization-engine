"""Command-line interface.

Examples
--------
Train on the synthetic grammar and print the full report::

    python -m sindhi_diacritization.cli evaluate

Diacritize one synthetic-grammar word (model trains on the fly)::

    python -m sindhi_diacritization.cli predict ابتڪنلھ
"""

from __future__ import annotations

import argparse

from .data import build_dataset
from .experiment import format_report, run_experiment
from .model import StructuredAveragedPerceptron


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sindhi-diacritization",
        description=(
            "Synthetic Sindhi Arabic-script diacritization with a "
            "structured averaged perceptron (synthetic data only)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    eval_parser = sub.add_parser("evaluate", help="run the full experiment")
    eval_parser.add_argument("--epochs", type=int, default=10)
    eval_parser.add_argument("--seed", type=int, default=42)

    predict_parser = sub.add_parser(
        "predict", help="predict diacritic labels for one word"
    )
    predict_parser.add_argument("word", help="word in Arabic script")
    predict_parser.add_argument("--epochs", type=int, default=10)
    predict_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.command == "evaluate":
        results = run_experiment(
            {"epochs": args.epochs, "seed": args.seed}
        )
        print(format_report(results))
        return 0

    dataset = build_dataset(seed=args.seed)
    model = StructuredAveragedPerceptron().fit(
        dataset.train, epochs=args.epochs, seed=args.seed
    )
    labels = model.predict_word(args.word)
    for char, label in zip(args.word, labels):
        print(f"{char}\t{label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
