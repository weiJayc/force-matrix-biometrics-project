from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from .recognizer import (
    EXPECTED_USERS,
    EXPERIMENT_ROOTS,
    RecognitionError,
    load_average_eer_result,
    load_model,
    recognize_csv,
    recognize_many,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTERED_CSV = PROJECT_ROOT / "dataset" / "Andy" / "20260930_152137_364520.csv"
UNKNOWN_CSV = sorted((PROJECT_ROOT / "dataset" / "background").glob("*.csv"))[0]


class AverageEERRecognizerTests(unittest.TestCase):
    def test_paired_average_curve_thresholds_are_loaded_from_summary(self) -> None:
        temporal = load_average_eer_result("Temporal Split")
        random = load_average_eer_result("Random Split")

        self.assertAlmostEqual(temporal["average_eer"], 0.37356861888111903)
        self.assertAlmostEqual(temporal["threshold"], 0.5406555944055944)
        self.assertAlmostEqual(random["average_eer"], 0.24398974867724868)
        self.assertAlmostEqual(random["threshold"], 0.620281746031746)
        self.assertNotEqual(temporal["average_eer"], temporal["threshold"])
        self.assertNotEqual(random["average_eer"], random["threshold"])
        self.assertIn("all_unknowns_average_eer_summary.csv", temporal["source"])
        self.assertIn("all_unknowns_average_eer_summary.csv", random["source"])
        self.assertIn("all_unknowns_average_eer_curve.csv", temporal["curve_source"])
        self.assertIn("all_unknowns_average_eer_curve.csv", random["curve_source"])

    def test_average_eer_result_requires_its_curve_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment_root = Path(directory)
            summary_path = experiment_root / "all_unknowns_average_eer_summary.csv"
            summary_path.write_text(
                "scenario_count,eer,eer_threshold,far_at_eer,frr_at_eer,method\n"
                "8,0.2,0.6,0.2,0.2,linear_interpolation\n",
                encoding="utf-8",
            )
            with patch.dict(EXPERIMENT_ROOTS, {"Temporal Split": experiment_root}):
                with self.assertRaisesRegex(RecognitionError, "Average FAR/FRR curve is missing"):
                    load_average_eer_result("Temporal Split")

    def test_both_saved_models_are_eight_class_and_split_specific(self) -> None:
        temporal, temporal_metadata = load_model("Temporal Split")
        random, random_metadata = load_model("Random Split")

        for model in (temporal, random):
            self.assertEqual(model.n_features_in_, 67)
            self.assertEqual(model.n_estimators, 100)
            self.assertEqual(set(str(label) for label in model.classes_), set(EXPECTED_USERS))
        self.assertEqual(temporal_metadata["threshold"], 0.5406555944055944)
        self.assertEqual(random_metadata["threshold"], 0.620281746031746)
        self.assertEqual(temporal_metadata["model_type"], "Temporal Split")
        self.assertEqual(random_metadata["model_type"], "Random Split")

    def test_registered_and_background_csvs_produce_eight_class_probabilities(self) -> None:
        model, metadata = load_model("Temporal Split")
        results, summary = recognize_many(
            [REGISTERED_CSV, UNKNOWN_CSV], model, metadata
        )

        self.assertEqual(summary["processed"], 2)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(results[0]["status"], "OK")
        self.assertEqual(results[0]["label_role"], "Registered")
        self.assertEqual(len(results[0]["probabilities"]), 8)
        self.assertEqual(results[1]["status"], "OK")
        self.assertEqual(results[1]["label_role"], "Outside registered classes")
        for result in results:
            self.assertEqual(
                result["decision"],
                "Accept"
                if result["recognition_score"] >= result["threshold"]
                else "Reject",
            )
            self.assertAlmostEqual(
                sum(probability for _, probability in result["probabilities"]), 1.0
            )

    def test_label_does_not_gate_or_change_prediction(self) -> None:
        model, metadata = load_model("Random Split")
        original = recognize_csv(REGISTERED_CSV, model, metadata)

        with tempfile.TemporaryDirectory() as directory:
            altered_path = Path(directory) / "conflicting_labels.csv"
            frame = pd.read_csv(REGISTERED_CSV)
            frame.loc[0, "label"] = "Some other label"
            frame.to_csv(altered_path, index=False)
            altered = recognize_csv(altered_path, model, metadata)

            no_label_path = Path(directory) / "no_label.csv"
            frame.drop(columns=["label"]).to_csv(no_label_path, index=False)
            no_label = recognize_csv(no_label_path, model, metadata)

        self.assertEqual(original["status"], "OK")
        self.assertEqual(altered["status"], "OK")
        self.assertEqual(no_label["status"], "OK")
        self.assertEqual(original["predicted_user"], altered["predicted_user"])
        self.assertEqual(original["recognition_score"], altered["recognition_score"])
        self.assertEqual(original["probabilities"], altered["probabilities"])
        self.assertEqual(altered["true_label"], None)
        self.assertEqual(no_label["true_label"], None)
        self.assertEqual(original["predicted_user"], no_label["predicted_user"])
        self.assertEqual(original["probabilities"], no_label["probabilities"])

    def test_bad_csv_is_reported_without_blocking_a_valid_file(self) -> None:
        model, metadata = load_model("Random Split")
        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "too_short.csv"
            with invalid_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([f"value_{index}" for index in range(16)])
                for _ in range(49):
                    writer.writerow([0] * 16)

            results, summary = recognize_many(
                [invalid_path, REGISTERED_CSV], model, metadata
            )

        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["processed"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(results[0]["status"], "Error")
        self.assertIn("50 Frames", results[0]["error"])
        self.assertEqual(results[1]["status"], "OK")


if __name__ == "__main__":
    unittest.main()
