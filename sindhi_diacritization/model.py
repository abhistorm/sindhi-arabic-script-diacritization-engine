"""Structured averaged perceptron with Viterbi decoding, from scratch.

The model scores a label sequence ``y`` for characters ``x`` as::

    score(x, y) = sum_i  emission_i[y_i]                (feature weights)
                + start[y_0]                            (start transitions)
                + sum_i  transition[y_{i-1}, y_i]       (label transitions)

Training is the classic structured perceptron (Collins, 2002): decode
with Viterbi, and on a mistake add the gold feature counts and subtract
the predicted ones.  Weights are *averaged* over every training step
(the averaged perceptron), which is what is used for final decoding --
this damps the oscillation of the plain perceptron on separable data.

Implementation notes: features are interned to integer ids and emission
weights live in one dense ``(n_features, n_labels)`` matrix, so a word's
emission matrix is a single ``np.add.at`` gather.  Averaging uses the
standard lazy timestamp trick per feature row.  Only the standard
library and NumPy are used; no sklearn, no CRF library.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import numpy as np

from .data import LABELS, LABEL_TO_INDEX, Example
from .features import word_features

FeatureFn = Callable[[tuple[str, ...]], list[list[str]]]
N_LABELS = len(LABELS)

# Coarse label categories for factorised transitions.  Exact label
# bigrams memorise training templates (e.g. KASRA->FATHA only occurs in
# some templates) and therefore hurt compositional generalisation to
# held-out templates; category transitions capture the phonotactics
# (NONE / vowel / SUKUN / SHADDA sequencing) without memorising which
# specific vowels co-occur.  ``transition_mode="exact"`` keeps the
# classic exact-bigram variant for ablation.
LABEL_CATEGORY = {
    "NONE": 0,
    "FATHA": 1,
    "DAMMA": 1,
    "KASRA": 1,
    "SUKUN": 2,
    "SHADDA": 3,
}
_CATEGORY_OF = np.array([LABEL_CATEGORY[label] for label in LABELS])
N_CATEGORIES = 4


def viterbi(
    emissions: np.ndarray,
    transitions: np.ndarray,
    start: np.ndarray,
) -> list[int]:
    """Highest-scoring label sequence for one word.

    ``emissions`` has shape ``(length, n_labels)``; ``transitions`` and
    ``start`` describe label-to-label and start-to-label scores.
    Ties are broken toward the lowest label index (NumPy ``argmax``).
    """
    length, n_labels = emissions.shape
    if length == 0:
        return []
    dp = np.empty((length, n_labels), dtype=float)
    back = np.zeros((length, n_labels), dtype=int)
    dp[0] = start + emissions[0]
    for i in range(1, length):
        scores = dp[i - 1][:, None] + transitions
        back[i] = np.argmax(scores, axis=0)
        dp[i] = scores[back[i], np.arange(n_labels)] + emissions[i]
    path = [int(np.argmax(dp[length - 1]))]
    for i in range(length - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()
    return path


def sequence_score(
    emissions: np.ndarray,
    transitions: np.ndarray,
    start: np.ndarray,
    path: Sequence[int],
) -> float:
    """Total score of a label sequence (used to verify Viterbi in tests)."""
    if not path:
        return 0.0
    total = float(start[path[0]] + emissions[0, path[0]])
    for i in range(1, len(path)):
        total += float(transitions[path[i - 1], path[i]] + emissions[i, path[i]])
    return total


class StructuredAveragedPerceptron:
    """Averaged structured perceptron over sparse string features."""

    def __init__(
        self,
        feature_fn: FeatureFn = word_features,
        use_transitions: bool = True,
        transition_mode: str = "category",
    ) -> None:
        if transition_mode not in ("category", "exact"):
            raise ValueError(
                f"transition_mode must be 'category' or 'exact', "
                f"got {transition_mode!r}"
            )
        self.feature_fn = feature_fn
        self.use_transitions = use_transitions
        self.transition_mode = transition_mode
        self._trans_index = (
            _CATEGORY_OF if transition_mode == "category"
            else np.arange(N_LABELS)
        )
        self._n_trans = (
            N_CATEGORIES if transition_mode == "category" else N_LABELS
        )
        self._feature_to_id: dict[str, int] = {}
        capacity = 1024
        self._weights = np.zeros((capacity, N_LABELS))
        self._totals = np.zeros((capacity, N_LABELS))
        self._timestamps = np.zeros(capacity, dtype=int)
        # Transition/start parameters live in category space (or exact
        # label space in exact mode); expanded matrices are cached.
        self._trans_params = np.zeros((self._n_trans, self._n_trans))
        self._start_params = np.zeros(self._n_trans)
        self._trans_total = np.zeros((self._n_trans, self._n_trans))
        self._start_total = np.zeros(self._n_trans)
        self._expanded_dirty = True
        self._expanded_transitions = np.zeros((N_LABELS, N_LABELS))
        self._expanded_start = np.zeros(N_LABELS)
        self._trans_timestamp = 0
        self._step = 0
        self._averaged = False
        self.training_history: list[dict[str, float]] = []

    # -- feature interning -------------------------------------------------
    def _intern(self, feat: str) -> int:
        fid = self._feature_to_id.get(feat)
        if fid is not None:
            return fid
        fid = len(self._feature_to_id)
        if fid >= self._weights.shape[0]:
            grow = self._weights.shape[0]
            self._weights = np.vstack([self._weights, np.zeros((grow, N_LABELS))])
            self._totals = np.vstack([self._totals, np.zeros((grow, N_LABELS))])
            self._timestamps = np.concatenate(
                [self._timestamps, np.zeros(grow, dtype=int)]
            )
        self._feature_to_id[feat] = fid
        self._timestamps[fid] = self._step
        return fid

    def _encode(
        self, feats: list[list[str]], intern: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Flatten per-position features to (feature_ids, position_index)."""
        flat: list[int] = []
        positions: list[int] = []
        for i, position_feats in enumerate(feats):
            for feat in position_feats:
                if intern:
                    flat.append(self._intern(feat))
                    positions.append(i)
                else:
                    fid = self._feature_to_id.get(feat)
                    if fid is not None:
                        flat.append(fid)
                        positions.append(i)
        return (
            np.array(flat, dtype=int),
            np.array(positions, dtype=int),
        )

    # -- scoring -----------------------------------------------------------
    def _decode_encoded(
        self, flat_ids: np.ndarray, positions: np.ndarray, length: int
    ) -> list[int]:
        emissions = np.zeros((length, N_LABELS))
        if flat_ids.size:
            np.add.at(emissions, positions, self._weights[flat_ids])
        if not self.use_transitions:
            return [int(y) for y in np.argmax(emissions, axis=1)]
        if self._expanded_dirty:
            idx = self._trans_index
            self._expanded_transitions = self._trans_params[np.ix_(idx, idx)]
            self._expanded_start = self._start_params[idx]
            self._expanded_dirty = False
        return viterbi(
            emissions, self._expanded_transitions, self._expanded_start
        )

    def predict_indices(self, chars: tuple[str, ...]) -> list[int]:
        if not chars:
            return []
        flat_ids, positions = self._encode(self.feature_fn(chars), intern=False)
        return self._decode_encoded(flat_ids, positions, len(chars))

    def predict(self, chars: tuple[str, ...]) -> list[str]:
        return [LABELS[i] for i in self.predict_indices(chars)]

    def predict_word(self, word: str) -> list[str]:
        return self.predict(tuple(word))

    # -- training ----------------------------------------------------------
    def _flush_feature(self, fid: int) -> None:
        elapsed = self._step - int(self._timestamps[fid])
        if elapsed:
            self._totals[fid] += elapsed * self._weights[fid]
            self._timestamps[fid] = self._step

    def _flush_transitions(self) -> None:
        elapsed = self._step - self._trans_timestamp
        if elapsed:
            self._trans_total += elapsed * self._trans_params
            self._start_total += elapsed * self._start_params
            self._trans_timestamp = self._step

    def _update(
        self,
        feats: list[list[str]],
        gold: list[int],
        predicted: list[int],
    ) -> None:
        for i, position_feats in enumerate(feats):
            if gold[i] == predicted[i]:
                continue
            for feat in position_feats:
                fid = self._feature_to_id[feat]
                self._flush_feature(fid)
                self._weights[fid, gold[i]] += 1.0
                self._weights[fid, predicted[i]] -= 1.0
        if self.use_transitions:
            self._flush_transitions()
            idx = self._trans_index
            self._start_params[idx[gold[0]]] += 1.0
            self._start_params[idx[predicted[0]]] -= 1.0
            for i in range(1, len(gold)):
                self._trans_params[idx[gold[i - 1]], idx[gold[i]]] += 1.0
                self._trans_params[
                    idx[predicted[i - 1]], idx[predicted[i]]
                ] -= 1.0
            self._expanded_dirty = True

    def _finalise_average(self) -> None:
        if self._averaged or self._step == 0:
            return
        n = len(self._feature_to_id)
        elapsed = (self._step - self._timestamps[:n])[:, None]
        self._totals[:n] += elapsed * self._weights[:n]
        self._weights[:n] = self._totals[:n] / self._step
        self._flush_transitions()
        self._trans_params = self._trans_total / self._step
        self._start_params = self._start_total / self._step
        self._expanded_dirty = True
        self._averaged = True

    def fit(
        self,
        examples: Sequence[Example],
        epochs: int = 15,
        seed: int = 42,
    ) -> "StructuredAveragedPerceptron":
        if not examples:
            raise ValueError("cannot fit on an empty training set")
        rng = random.Random(seed)
        prepared = []
        for ex in examples:
            feats = self.feature_fn(ex.chars)
            flat_ids, positions = self._encode(feats, intern=True)
            gold = [LABEL_TO_INDEX[y] for y in ex.labels]
            prepared.append((feats, flat_ids, positions, gold))
        order = list(range(len(prepared)))
        for epoch in range(epochs):
            rng.shuffle(order)
            mistakes = 0
            correct_chars = 0
            total_chars = 0
            for idx in order:
                feats, flat_ids, positions, gold = prepared[idx]
                predicted = self._decode_encoded(flat_ids, positions, len(gold))
                self._step += 1
                correct_chars += sum(
                    1 for g, p in zip(gold, predicted) if g == p
                )
                total_chars += len(gold)
                if predicted != gold:
                    mistakes += 1
                    self._update(feats, gold, predicted)
            self.training_history.append(
                {
                    "epoch": epoch + 1,
                    "word_mistakes": mistakes,
                    "online_char_accuracy": correct_chars / total_chars,
                }
            )
        self._finalise_average()
        return self

    @property
    def n_features(self) -> int:
        return len(self._feature_to_id)

    def feature_weight(self, feat: str, label: str) -> float:
        """Averaged weight of one feature for one label (0 if unseen)."""
        fid = self._feature_to_id.get(feat)
        if fid is None:
            return 0.0
        return float(self._weights[fid, LABEL_TO_INDEX[label]])


    @property
    def transitions(self) -> np.ndarray:
        """Expanded (n_labels x n_labels) transition score matrix."""
        idx = self._trans_index
        return self._trans_params[np.ix_(idx, idx)]

    @property
    def start(self) -> np.ndarray:
        """Expanded start-of-word score per label."""
        return self._start_params[self._trans_index]
