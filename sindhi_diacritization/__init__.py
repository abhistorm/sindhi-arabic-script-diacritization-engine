"""Synthetic Sindhi Arabic-script diacritization engine.

Structured averaged perceptron + Viterbi decoding from scratch, trained
and evaluated on a documented synthetic grammar (not real Sindhi data).
"""

from .baselines import DictionaryBaseline, MostFrequentBaseline
from .data import LABELS, Dataset, Example, build_dataset
from .metrics import evaluate
from .model import StructuredAveragedPerceptron, viterbi

__all__ = [
    "LABELS",
    "Dataset",
    "DictionaryBaseline",
    "Example",
    "MostFrequentBaseline",
    "StructuredAveragedPerceptron",
    "build_dataset",
    "evaluate",
    "viterbi",
]

__version__ = "1.0.0"
