import itertools
import unittest

import numpy as np

from sindhi_diacritization import StructuredAveragedPerceptron, build_dataset, evaluate
from sindhi_diacritization.data import LABELS
from sindhi_diacritization.features import (
    local_only_features,
    position_features,
    word_features,
)
from sindhi_diacritization.model import sequence_score, viterbi

WORD = tuple("ابتڪنھ")


class TestFeatures(unittest.TestCase):
    def test_one_feature_list_per_position(self):
        feats = word_features(WORD)
        self.assertEqual(len(feats), len(WORD))
        self.assertTrue(all(feats))

    def test_bias_everywhere(self):
        self.assertTrue(all("bias" in f for f in word_features(WORD)))

    def test_no_joint_melody_stress_conjunction(self):
        # Factorised features only: nothing may mention both the first
        # and penultimate character in one conjunction.
        for feats in word_features(WORD):
            for feat in feats:
                self.assertFalse("first=" in feat and "penult=" in feat)

    def test_melody_and_stress_features_present(self):
        feats = position_features(WORD, 1)
        self.assertTrue(any(f.startswith("pos_end+first=") for f in feats))
        self.assertTrue(any(f.startswith("pos_end+penult=") for f in feats))

    def test_boundary_features(self):
        self.assertIn("prev_char=<s>", position_features(WORD, 0))
        self.assertIn("next_char=</s>", position_features(WORD, len(WORD) - 1))

    def test_position_out_of_range(self):
        with self.assertRaises(IndexError):
            position_features(WORD, len(WORD))

    def test_local_only_drops_word_context(self):
        for feats in local_only_features(WORD):
            for feat in feats:
                self.assertNotIn("first=", feat)
                self.assertNotIn("penult=", feat)


class TestViterbi(unittest.TestCase):
    def test_empty_sequence(self):
        self.assertEqual(
            viterbi(np.zeros((0, 3)), np.zeros((3, 3)), np.zeros(3)), []
        )

    def test_single_position(self):
        path = viterbi(
            np.array([[0.0, 5.0, 1.0]]), np.zeros((3, 3)), np.zeros(3)
        )
        self.assertEqual(path, [1])

    def test_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for length in (2, 3, 4, 5):
            emissions = rng.normal(size=(length, 4))
            transitions = rng.normal(size=(4, 4))
            start = rng.normal(size=4)
            path = viterbi(emissions, transitions, start)
            best = max(
                sequence_score(emissions, transitions, start, candidate)
                for candidate in itertools.product(range(4), repeat=length)
            )
            self.assertAlmostEqual(
                sequence_score(emissions, transitions, start, path), best
            )

    def test_transition_can_override_emission(self):
        emissions = np.array([[10.0, 0.0], [10.0, 9.0]])
        transitions = np.array([[0.0, 100.0], [0.0, 0.0]])
        self.assertEqual(viterbi(emissions, transitions, np.zeros(2)), [0, 1])

    def test_sequence_score_empty(self):
        self.assertEqual(
            sequence_score(np.zeros((0, 2)), np.zeros((2, 2)), np.zeros(2), []),
            0.0,
        )


class TestPerceptron(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_dataset(
            seed=11, n_train=1500, n_test_per_split=300,
            n_train_roots=200, n_test_roots=200,
        )
        cls.model = StructuredAveragedPerceptron().fit(cls.ds.train, epochs=8)

    def test_predict_length_and_labels(self):
        predicted = self.model.predict(WORD)
        self.assertEqual(len(predicted), len(WORD))
        self.assertTrue(set(predicted) <= set(LABELS))

    def test_predict_empty(self):
        self.assertEqual(self.model.predict(()), [])
        self.assertEqual(self.model.predict_word(""), [])

    def test_learns_seen_split_well(self):
        metrics = evaluate(self.ds.seen, self.model.predict)
        self.assertGreater(metrics["diacritic_accuracy"], 0.95)

    def test_generalises_to_unseen_roots(self):
        metrics = evaluate(self.ds.unseen_root, self.model.predict)
        self.assertGreater(metrics["diacritic_accuracy"], 0.95)

    def test_beats_chance_on_unseen_combination(self):
        metrics = evaluate(self.ds.unseen_combination, self.model.predict)
        self.assertGreater(metrics["diacritic_accuracy"], 0.75)

    def test_training_history_recorded(self):
        self.assertEqual(len(self.model.training_history), 8)
        self.assertEqual(self.model.training_history[0]["epoch"], 1)

    def test_online_accuracy_improves(self):
        history = self.model.training_history
        self.assertGreater(
            history[-1]["online_char_accuracy"],
            history[0]["online_char_accuracy"],
        )

    def test_features_interned(self):
        self.assertGreater(self.model.n_features, 100)

    def test_unseen_feature_weight_zero(self):
        self.assertEqual(
            self.model.feature_weight("char=ZZZ", "FATHA"), 0.0
        )

    def test_category_transitions_share_vowel_rows(self):
        # FATHA/DAMMA/KASRA are one category, so their transition rows
        # in the expanded matrix must be identical.
        transitions = self.model.transitions
        fatha, damma, kasra = (LABELS.index(x) for x in ("FATHA", "DAMMA", "KASRA"))
        np.testing.assert_allclose(transitions[fatha], transitions[damma])
        np.testing.assert_allclose(transitions[fatha], transitions[kasra])

    def test_exact_transition_mode_trains(self):
        model = StructuredAveragedPerceptron(transition_mode="exact").fit(
            self.ds.train[:400], epochs=3
        )
        self.assertEqual(len(model.predict(WORD)), len(WORD))

    def test_no_transitions_mode_trains(self):
        model = StructuredAveragedPerceptron(use_transitions=False).fit(
            self.ds.train[:400], epochs=3
        )
        metrics = evaluate(self.ds.seen, model.predict)
        self.assertGreater(metrics["diacritic_accuracy"], 0.9)

    def test_invalid_transition_mode_rejected(self):
        with self.assertRaises(ValueError):
            StructuredAveragedPerceptron(transition_mode="bogus")

    def test_fit_empty_rejected(self):
        with self.assertRaises(ValueError):
            StructuredAveragedPerceptron().fit([])

    def test_deterministic_training(self):
        a = StructuredAveragedPerceptron().fit(self.ds.train[:500], epochs=3, seed=5)
        b = StructuredAveragedPerceptron().fit(self.ds.train[:500], epochs=3, seed=5)
        self.assertEqual(
            [a.predict(ex.chars) for ex in self.ds.seen[:20]],
            [b.predict(ex.chars) for ex in self.ds.seen[:20]],
        )


if __name__ == "__main__":
    unittest.main()
