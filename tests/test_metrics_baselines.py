import unittest

from sindhi_diacritization.baselines import (
    DictionaryBaseline,
    MostFrequentBaseline,
)
from sindhi_diacritization.data import LABELS, Example, build_dataset
from sindhi_diacritization.metrics import evaluate, summarise


def make_example(chars, labels):
    return Example(tuple(chars), tuple(labels), ("ب", "ت", "ڪ"), (0, 1))


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.examples = [
            make_example("اب", ["NONE", "FATHA"]),
            make_example("ات", ["NONE", "DAMMA"]),
        ]

    def test_perfect_prediction(self):
        gold = {ex.word: list(ex.labels) for ex in self.examples}
        metrics = evaluate(self.examples, lambda chars: gold["".join(chars)])
        self.assertEqual(metrics["diacritic_accuracy"], 1.0)
        self.assertEqual(metrics["word_exact_match"], 1.0)

    def test_all_wrong(self):
        metrics = evaluate(self.examples, lambda chars: ["SUKUN"] * len(chars))
        self.assertEqual(metrics["diacritic_accuracy"], 0.0)
        self.assertEqual(metrics["word_exact_match"], 0.0)
        self.assertEqual(metrics["macro_f1"], 0.0)

    def test_half_correct(self):
        metrics = evaluate(
            self.examples, lambda chars: ["NONE", "SUKUN"][: len(chars)]
        )
        self.assertAlmostEqual(metrics["diacritic_accuracy"], 0.5)
        self.assertEqual(metrics["word_exact_match"], 0.0)

    def test_confusion_matrix_shape_and_counts(self):
        metrics = evaluate(self.examples, lambda chars: ["NONE"] * len(chars))
        matrix = metrics["confusion_matrix"]
        self.assertEqual(len(matrix), len(LABELS))
        self.assertTrue(all(len(row) == len(LABELS) for row in matrix))
        none = LABELS.index("NONE")
        self.assertEqual(matrix[none][none], 2)
        self.assertEqual(sum(sum(row) for row in matrix), 4)

    def test_per_label_support(self):
        metrics = evaluate(self.examples, lambda chars: ["NONE"] * len(chars))
        self.assertEqual(metrics["per_label"]["NONE"]["support"], 2)
        self.assertEqual(metrics["per_label"]["FATHA"]["support"], 1)
        self.assertEqual(metrics["per_label"]["SHADDA"]["support"], 0)

    def test_macro_f1_between_zero_and_one(self):
        metrics = evaluate(self.examples, lambda chars: ["NONE"] * len(chars))
        self.assertGreaterEqual(metrics["macro_f1"], 0.0)
        self.assertLessEqual(metrics["macro_f1"], 1.0)

    def test_empty_split_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([], lambda chars: [])

    def test_wrong_length_prediction_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.examples, lambda chars: ["NONE"])

    def test_summarise_keys(self):
        metrics = evaluate(self.examples, lambda chars: ["NONE"] * len(chars))
        self.assertEqual(
            set(summarise(metrics)),
            {"diacritic_accuracy", "word_exact_match", "macro_f1"},
        )


class TestBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_dataset(
            seed=13, n_train=800, n_test_per_split=200,
            n_train_roots=150, n_test_roots=150,
        )

    def test_most_frequent_predicts_one_label(self):
        baseline = MostFrequentBaseline().fit(self.ds.train)
        predicted = baseline.predict(tuple("ابتڪنھ"))
        self.assertEqual(len(set(predicted)), 1)
        self.assertEqual(predicted[0], baseline.label)

    def test_most_frequent_is_none_on_synthetic(self):
        baseline = MostFrequentBaseline().fit(self.ds.train)
        self.assertEqual(baseline.label, "NONE")

    def test_most_frequent_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            MostFrequentBaseline().predict(tuple("اب"))

    def test_most_frequent_empty_fit_raises(self):
        with self.assertRaises(ValueError):
            MostFrequentBaseline().fit([])

    def test_dictionary_memorises_training_words(self):
        baseline = DictionaryBaseline().fit(self.ds.train)
        ex = self.ds.train[0]
        self.assertEqual(baseline.predict(ex.chars), list(ex.labels))

    def test_dictionary_size_positive(self):
        baseline = DictionaryBaseline().fit(self.ds.train)
        self.assertGreater(baseline.dictionary_size, 100)

    def test_dictionary_fallback_for_unseen_word(self):
        baseline = DictionaryBaseline().fit(self.ds.train)
        predicted = baseline.predict(tuple("ابتڪنھ"))
        self.assertEqual(len(predicted), 6)
        self.assertTrue(set(predicted) <= set(LABELS))

    def test_dictionary_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            DictionaryBaseline().predict(tuple("اب"))

    def test_dictionary_empty_fit_raises(self):
        with self.assertRaises(ValueError):
            DictionaryBaseline().fit([])

    def test_dictionary_beats_most_frequent_on_seen(self):
        dictionary = DictionaryBaseline().fit(self.ds.train)
        most_frequent = MostFrequentBaseline().fit(self.ds.train)
        self.assertGreater(
            evaluate(self.ds.seen, dictionary.predict)["diacritic_accuracy"],
            evaluate(self.ds.seen, most_frequent.predict)["diacritic_accuracy"],
        )


if __name__ == "__main__":
    unittest.main()
