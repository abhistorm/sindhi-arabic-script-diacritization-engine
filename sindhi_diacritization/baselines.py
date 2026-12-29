"""Baselines: most-frequent diacritic and dictionary memorisation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from .data import Example


class MostFrequentBaseline:
    """Predict the single most frequent training label everywhere."""

    def __init__(self) -> None:
        self.label: str | None = None

    def fit(self, examples: Sequence[Example]) -> "MostFrequentBaseline":
        counts: Counter[str] = Counter()
        for ex in examples:
            counts.update(ex.labels)
        if not counts:
            raise ValueError("cannot fit on an empty training set")
        self.label = counts.most_common(1)[0][0]
        return self

    def predict(self, chars: tuple[str, ...]) -> list[str]:
        if self.label is None:
            raise RuntimeError("baseline is not fitted")
        return [self.label] * len(chars)


class DictionaryBaseline:
    """Memorise whole words; fall back to per-character majority label.

    This is the classic diacritization baseline: it is strong on words
    seen in training and degrades sharply on unseen roots/templates,
    which is exactly the generalisation gap the perceptron should close.
    """

    def __init__(self) -> None:
        self.word_labels: dict[str, tuple[str, ...]] = {}
        self.char_labels: dict[str, str] = {}
        self.fallback: str | None = None

    def fit(self, examples: Sequence[Example]) -> "DictionaryBaseline":
        word_counts: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
        char_counts: dict[str, Counter[str]] = defaultdict(Counter)
        overall: Counter[str] = Counter()
        for ex in examples:
            word_counts[ex.word][ex.labels] += 1
            for char, label in zip(ex.chars, ex.labels):
                char_counts[char][label] += 1
                overall[label] += 1
        if not overall:
            raise ValueError("cannot fit on an empty training set")
        self.word_labels = {
            word: counter.most_common(1)[0][0]
            for word, counter in word_counts.items()
        }
        self.char_labels = {
            char: counter.most_common(1)[0][0]
            for char, counter in char_counts.items()
        }
        self.fallback = overall.most_common(1)[0][0]
        return self

    def predict(self, chars: tuple[str, ...]) -> list[str]:
        if self.fallback is None:
            raise RuntimeError("baseline is not fitted")
        memorised = self.word_labels.get("".join(chars))
        if memorised is not None and len(memorised) == len(chars):
            return list(memorised)
        return [self.char_labels.get(c, self.fallback) for c in chars]

    @property
    def dictionary_size(self) -> int:
        return len(self.word_labels)
