import random
import unittest

from sindhi_diacritization.data import (
    ALL_TEMPLATES,
    CONSONANTS,
    HELD_OUT_TEMPLATES,
    LABELS,
    MELODY_PREFIXES,
    STRESS_SUFFIXES,
    TRAIN_TEMPLATES,
    build_dataset,
    char_class,
    make_example,
    root_vowel,
    sample_roots,
)


class TestGrammar(unittest.TestCase):
    def test_labels_unique(self):
        self.assertEqual(len(LABELS), len(set(LABELS)))

    def test_inventory_has_sindhi_specific_letters(self):
        for char in "ڀڄڇڍڙڪڳڻ":
            self.assertIn(char, CONSONANTS)

    def test_templates_partition(self):
        self.assertEqual(len(ALL_TEMPLATES), 9)
        self.assertEqual(len(TRAIN_TEMPLATES), 6)
        self.assertEqual(len(HELD_OUT_TEMPLATES), 3)
        self.assertFalse(set(TRAIN_TEMPLATES) & set(HELD_OUT_TEMPLATES))

    def test_char_class_known_and_carrier(self):
        self.assertEqual(char_class("ب"), "labial")
        self.assertEqual(char_class("ا"), "carrier")

    def test_stressed_slot_is_shadda(self):
        root = ("ب", "ت", "ڪ")
        for stress in range(3):
            self.assertEqual(root_vowel(root, stress, 0, stress), "SHADDA")

    def test_lowering_rule(self):
        # Melody 0 slot 1 base is KASRA; guttural ح lowers it to FATHA.
        root = ("ب", "ح", "ڪ")
        self.assertEqual(root_vowel(root, 1, 0, 0), "FATHA")

    def test_labial_rounding_rule(self):
        # Melody 0 slot 1 base KASRA on labial ب rounds to DAMMA.
        root = ("ت", "ب", "ڪ")
        self.assertEqual(root_vowel(root, 1, 0, 0), "DAMMA")

    def test_nasal_harmony_rule(self):
        # Melody 0 slot 0 base FATHA before nasal م becomes DAMMA.
        root = ("ب", "م", "ڪ")
        self.assertEqual(root_vowel(root, 0, 0, 1), "DAMMA")

    def test_coda_devoicing_rule(self):
        # Unstressed guttural in slot 2 becomes SUKUN.
        root = ("ب", "ت", "ح")
        self.assertEqual(root_vowel(root, 2, 0, 0), "SUKUN")

    def test_no_devoicing_when_stressed(self):
        root = ("ب", "ت", "ح")
        self.assertEqual(root_vowel(root, 2, 0, 2), "SHADDA")

    def test_root_vowel_rejects_bad_slot(self):
        with self.assertRaises(ValueError):
            root_vowel(("ب", "ت", "ڪ"), 3, 0, 0)

    def test_make_example_structure(self):
        rng = random.Random(0)
        ex = make_example(("ب", "ت", "ڪ"), (1, 2), rng)
        self.assertEqual(ex.chars[0], MELODY_PREFIXES[1])
        self.assertEqual(ex.chars[-2], STRESS_SUFFIXES[2])
        self.assertEqual(ex.labels[0], "NONE")
        self.assertEqual(ex.labels[-2], "SUKUN")
        self.assertEqual(ex.labels[-1], "NONE")
        self.assertEqual(len(ex.chars), len(ex.labels))
        self.assertIn(len(ex.chars), (6, 7))

    def test_make_example_labels_valid(self):
        rng = random.Random(1)
        for _ in range(50):
            root = tuple(rng.sample(CONSONANTS, 3))
            ex = make_example(root, rng.choice(ALL_TEMPLATES), rng)
            self.assertTrue(set(ex.labels) <= set(LABELS))

    def test_sample_roots_distinct_consonants(self):
        roots = sample_roots(50, random.Random(2))
        self.assertEqual(len(set(roots)), 50)
        for root in roots:
            self.assertEqual(len(set(root)), 3)


class TestDatasetSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_dataset(
            seed=7, n_train=300, n_test_per_split=100,
            n_train_roots=60, n_test_roots=60,
        )

    def test_split_sizes(self):
        self.assertEqual(len(self.ds.train), 300)
        for examples in self.ds.splits().values():
            self.assertEqual(len(examples), 100)

    def test_roots_disjoint(self):
        self.assertFalse(set(self.ds.train_roots) & set(self.ds.test_roots))

    def test_unseen_root_split_uses_only_test_roots(self):
        test_roots = set(self.ds.test_roots)
        self.assertTrue(all(ex.root in test_roots for ex in self.ds.unseen_root))
        self.assertTrue(
            all(ex.root in test_roots for ex in self.ds.unseen_combination)
        )

    def test_train_never_uses_held_out_templates(self):
        self.assertTrue(
            all(ex.template in TRAIN_TEMPLATES for ex in self.ds.train)
        )

    def test_unseen_template_split_uses_only_held_out(self):
        self.assertTrue(
            all(ex.template in HELD_OUT_TEMPLATES
                for ex in self.ds.unseen_template)
        )
        self.assertTrue(
            all(ex.template in HELD_OUT_TEMPLATES
                for ex in self.ds.unseen_combination)
        )

    def test_seen_split_uses_train_roots_and_templates(self):
        train_roots = set(self.ds.train_roots)
        self.assertTrue(all(ex.root in train_roots for ex in self.ds.seen))
        self.assertTrue(
            all(ex.template in TRAIN_TEMPLATES for ex in self.ds.seen)
        )

    def test_deterministic_for_same_seed(self):
        again = build_dataset(
            seed=7, n_train=300, n_test_per_split=100,
            n_train_roots=60, n_test_roots=60,
        )
        self.assertEqual(
            [ex.word for ex in self.ds.train],
            [ex.word for ex in again.train],
        )

    def test_different_seed_differs(self):
        other = build_dataset(
            seed=8, n_train=300, n_test_per_split=100,
            n_train_roots=60, n_test_roots=60,
        )
        self.assertNotEqual(
            [ex.word for ex in self.ds.train],
            [ex.word for ex in other.train],
        )


if __name__ == "__main__":
    unittest.main()
