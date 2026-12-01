from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from .recognizer import (
    available_scenarios,
    load_scenario,
    recognize_csv,
    recognize_many,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class AllUnknownScenarioTests(unittest.TestCase):
    def test_both_model_families_have_eight_saved_scenarios(self) -> None:
        for model_type in ("Temporal Split", "Random Split"):
            with self.subTest(model_type=model_type):
                scenarios = available_scenarios(model_type)
                self.assertEqual(len(scenarios), 8)
                self.assertIn("Joanna", scenarios)

    def test_scenario_loads_its_own_model_classes_and_threshold(self) -> None:
        temporal = load_scenario("Temporal Split", "666")
        random = load_scenario("Random Split", "666")

        self.assertNotEqual(temporal.threshold, random.threshold)
        self.assertAlmostEqual(temporal.threshold, 0.5304691358024691)
        self.assertAlmostEqual(random.threshold, 0.6105)
        self.assertEqual(temporal.model.n_features_in_, 67)
        self.assertEqual(random.model.n_features_in_, 67)
        self.assertEqual(temporal.model.n_estimators, 100)
        self.assertEqual(random.model.n_estimators, 100)
        self.assertNotIn("666", temporal.enrolled_users)
        self.assertNotIn("666", random.enrolled_users)
        self.assertEqual(set(temporal.enrolled_users), set(temporal.model.classes_))
        self.assertEqual(set(random.enrolled_users), set(random.model.classes_))

    def test_csv_label_does_not_change_prediction(self) -> None:
        csv_path = (
            PROJECT_ROOT
            / "dataset"
            / "666"
            / "20261030_164316_048638.csv"
        )
        scenario = load_scenario("Random Split", "666")
        original = recognize_csv(csv_path, scenario)

        with tempfile.TemporaryDirectory() as directory:
            altered_path = Path(directory) / "label_changed.csv"
            frame = pd.read_csv(csv_path)
            frame["label"] = "Joanna"
            frame.to_csv(altered_path, index=False)
            altered = recognize_csv(altered_path, scenario)

        self.assertEqual(original["status"], "OK")
        self.assertEqual(altered["status"], "OK")
        self.assertEqual(original["predicted_identity"], altered["predicted_identity"])
        self.assertEqual(original["confidence"], altered["confidence"])
        self.assertEqual(original["acceptance"], altered["acceptance"])
        self.assertEqual(original["label_role"], "Held-out Unknown")
        self.assertEqual(altered["true_label"], "Joanna")
        self.assertEqual(altered["label_role"], "Registered")

    def test_batch_summary_uses_label_only_for_post_prediction_evaluation(self) -> None:
        known_csv = (
            PROJECT_ROOT / "dataset" / "666" / "20261030_164316_048638.csv"
        )
        held_out_csv = (
            PROJECT_ROOT / "dataset" / "Joanna" / "20260930_153756_667925.csv"
        )
        scenario = load_scenario("Random Split", "Joanna")

        results, summary = recognize_many([known_csv, held_out_csv], scenario)

        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["processed"], 2)
        self.assertEqual(summary["registered_labeled"], 1)
        self.assertEqual(summary["held_out_unknown_labeled"], 1)
        self.assertEqual(len(results[0]["probabilities"]), 7)
        for row in results:
            self.assertEqual(
                row["acceptance"],
                "Accept" if row["confidence"] >= scenario.threshold else "Reject",
            )
            self.assertEqual(row["threshold"], scenario.threshold)

    def test_bad_frame_count_is_reported_as_one_file_error(self) -> None:
        scenario = load_scenario("Temporal Split", "Joanna")
        valid_csv = PROJECT_ROOT / "dataset" / "Andy" / "20260930_152137_364520.csv"
        with tempfile.TemporaryDirectory() as directory:
            bad_csv = Path(directory) / "too_short.csv"
            with bad_csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                columns = ["label", "frame_index", *[f"value_{i}" for i in range(16)]]
                writer.writerow(columns)
                for index in range(49):
                    writer.writerow(["Amber", index, *([0] * 16)])

            results, summary = recognize_many([bad_csv, valid_csv], scenario)

        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["processed"], 1)
        self.assertEqual(results[0]["status"], "Error")
        self.assertIn("50", results[0]["error"])
        self.assertEqual(results[0]["probabilities"], [])
        self.assertEqual(results[1]["status"], "OK")


if __name__ == "__main__":
    unittest.main()
