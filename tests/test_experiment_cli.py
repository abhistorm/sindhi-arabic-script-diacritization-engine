import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from sindhi_diacritization.cli import main as cli_main
from sindhi_diacritization.experiment import format_report, run_experiment

SMALL = {
    "seed": 3,
    "n_train": 1200,
    "n_test_per_split": 200,
    "n_train_roots": 150,
    "n_test_roots": 150,
    "epochs": 5,
}


class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_experiment(SMALL, write_outputs=False)

    def test_all_splits_and_models_present(self):
        self.assertEqual(
            set(self.results["splits"]),
            {"seen", "unseen_root", "unseen_template", "unseen_combination"},
        )
        for models in self.results["splits"].values():
            self.assertEqual(
                set(models),
                {
                    "structured_perceptron",
                    "dictionary_baseline",
                    "most_frequent_baseline",
                },
            )

    def test_ablations_present(self):
        self.assertEqual(
            set(self.results["ablations"]),
            {
                "no_transitions",
                "exact_label_transitions",
                "local_features_only",
            },
        )

    def test_perceptron_beats_baselines_everywhere(self):
        for split, models in self.results["splits"].items():
            perceptron = models["structured_perceptron"]["diacritic_accuracy"]
            for baseline in ("dictionary_baseline", "most_frequent_baseline"):
                self.assertGreater(
                    perceptron,
                    models[baseline]["diacritic_accuracy"],
                    f"{split} vs {baseline}",
                )

    def test_results_are_json_serialisable(self):
        json.dumps(self.results)

    def test_synthetic_note_present(self):
        self.assertIn("synthetic", self.results["data_note"].lower())

    def test_format_report_mentions_splits(self):
        report = format_report(self.results)
        for split in self.results["splits"]:
            self.assertIn(split, report)

    def test_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp) / "results"
            images_dir = Path(tmp) / "images"
            run_experiment(
                SMALL, results_dir=results_dir, images_dir=images_dir
            )
            saved = json.loads((results_dir / "results.json").read_text())
            self.assertIn("splits", saved)
            images = sorted(p.name for p in images_dir.glob("*.png"))
            self.assertEqual(
                images,
                [
                    "accuracy_by_split.png",
                    "confusion_matrix.png",
                    "per_label_f1.png",
                ],
            )
            for image in images_dir.glob("*.png"):
                self.assertGreater(image.stat().st_size, 1000)


class TestCli(unittest.TestCase):
    def test_predict_command(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli_main(["predict", "ابتڪنھ", "--epochs", "3"])
        self.assertEqual(code, 0)
        lines = buffer.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 6)
        self.assertTrue(all("\t" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
