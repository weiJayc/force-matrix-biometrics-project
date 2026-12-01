from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest

import joblib
import numpy as np

from AI.authentication.average_eer_offline_rf_recognizer.recognizer import (
    EXPECTED_USERS,
    FEATURE_COUNT,
    RecognitionError,
    load_model,
    model_directory,
    recognize_csv,
    validate_pressure_csv,
)
from force_matrix_biometrics.profiles import HEATMAP_PROFILE
from force_matrix_biometrics.serial_io import packet_to_grid, read_one_packet
from realtime_authentication.pressure_sources import (
    CsvReplayPressureSource,
    estimate_serial_minimum_frame_interval_seconds,
)

from .config import RealtimeRFConfig
from .recognizer import recognize_sequence
from .service import RealtimeRFAuthenticationService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = PROJECT_ROOT / "dataset" / "666" / "20261030_164316_048638.csv"


class _ByteSerial:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self, size: int = 1) -> bytes:
        result = self._data[:size]
        self._data = self._data[size:]
        return result


class _FinitePressureSource:
    status_label = "Simulated pressure source"

    def __init__(self, frames: list[np.ndarray], delay: float = 0.0) -> None:
        self.frames = frames
        self.delay = delay
        self.index = 0
        self.closed = False

    def open(self) -> None:
        return None

    def begin_capture(self) -> None:
        self.index = 0

    def read_frame(self, stop_event) -> np.ndarray | None:
        if stop_event.wait(self.delay):
            return None
        if self.index >= len(self.frames):
            raise StopIteration("Synthetic pressure stream ended.")
        frame = self.frames[self.index]
        self.index += 1
        return frame.copy()

    def close(self) -> None:
        self.closed = True


class _FailingPressureSource(_FinitePressureSource):
    status_label = "Failed pressure source"

    def open(self) -> None:
        raise OSError("simulated COM4 disconnect")


class RealtimeManualCaptureTests(unittest.TestCase):
    def _load_artifact(self, model_type: str):
        directory = model_directory(model_type)
        bundle = joblib.load(directory / "random_forest_model.pkl")
        metadata = json.loads(
            (directory / "metadata.json").read_text(encoding="utf-8")
        )
        return bundle["model"], metadata

    def _run_service(
        self,
        pressure,
        model,
        metadata,
        output_dir: Path,
        *,
        single_capture: bool,
        on_event=None,
    ) -> list[dict]:
        config = RealtimeRFConfig(
            eer_threshold=float(metadata["threshold"]),
            simulation_frame_interval_seconds=0.001,
            max_capture_seconds=5,
            output_dir=output_dir,
        )
        service = RealtimeRFAuthenticationService(config, pressure, model, metadata)
        stop_event = threading.Event()
        start_event = threading.Event()
        start_event.set()
        cancel_event = threading.Event()
        events: list[dict] = []

        def emit(event: dict) -> None:
            events.append(event)
            if on_event is not None:
                on_event(event, stop_event, cancel_event)
            if event["type"] == "recognition_result" and single_capture:
                stop_event.set()

        service.run(
            stop_event,
            start_event,
            cancel_event,
            emit,
            single_capture=single_capture,
        )
        return events

    def test_existing_serial_parser_decodes_exact_16_sensor_packet(self) -> None:
        values = np.arange(16, dtype="<u2").reshape(4, 4) + 100
        packet = HEATMAP_PROFILE.header + values.tobytes() + b"\x7f"
        self.assertEqual(len(packet), 35)
        parsed = read_one_packet(_ByteSerial(packet), HEATMAP_PROFILE)
        self.assertEqual(parsed, packet)
        np.testing.assert_array_equal(packet_to_grid(parsed, HEATMAP_PROFILE), values)
        self.assertAlmostEqual(
            estimate_serial_minimum_frame_interval_seconds(), 35 * 10 / 115200
        )

    def test_saved_models_keep_split_thresholds_and_67_features(self) -> None:
        expected_thresholds = {
            "Temporal Split": 0.5406555944055944,
            "Random Split": 0.620281746031746,
        }
        for model_type, threshold in expected_thresholds.items():
            model, metadata = self._load_artifact(model_type)
            self.assertEqual(metadata["model_type"], model_type)
            self.assertEqual(metadata["threshold"], threshold)
            self.assertEqual(metadata["feature_dimension"], FEATURE_COUNT)
            self.assertEqual(model.n_features_in_, FEATURE_COUNT)
            self.assertEqual(set(str(label) for label in model.classes_), set(EXPECTED_USERS))

    def test_sequence_recognizer_matches_offline_csv_output(self) -> None:
        model, metadata = self._load_artifact("Temporal Split")
        sequence = validate_pressure_csv(SAMPLE_CSV)
        sequence_result = recognize_sequence(
            sequence,
            model,
            metadata,
            SAMPLE_CSV,
        )
        offline_result = recognize_csv(SAMPLE_CSV, model, metadata)
        self.assertEqual(sequence_result["status"], "OK")
        self.assertEqual(sequence_result["predicted_user"], offline_result["predicted_user"])
        self.assertEqual(
            sequence_result["recognition_score"], offline_result["recognition_score"]
        )
        self.assertEqual(sequence_result["threshold"], metadata["threshold"])
        self.assertEqual(sequence_result["decision"], offline_result["decision"])

    def test_offline_loader_keeps_eer_source_validation(self) -> None:
        for model_type in ("Temporal Split", "Random Split"):
            try:
                model, metadata = load_model(model_type)
            except RecognitionError as error:
                self.assertTrue(
                    "summary is missing" in str(error)
                    or "curve is missing" in str(error),
                    str(error),
                )
            else:
                self.assertEqual(metadata["model_type"], model_type)
                self.assertEqual(len(model.classes_), 8)

    def test_csv_replay_collects_50_then_matches_offline_recognition(self) -> None:
        model, metadata = self._load_artifact("Temporal Split")
        sequence = validate_pressure_csv(SAMPLE_CSV)
        pressure = CsvReplayPressureSource(SAMPLE_CSV, 0)
        with tempfile.TemporaryDirectory() as output:
            events = self._run_service(
                pressure,
                model,
                metadata,
                Path(output),
                single_capture=True,
            )
            event = next(item for item in events if item["type"] == "recognition_result")
            offline_result = recognize_csv(
                Path(event["raw_csv_path"]), model, metadata
            )

        self.assertEqual(event["frame_count"], 50)
        self.assertEqual(event["result"]["status"], "OK")
        self.assertEqual(event["result"]["predicted_user"], offline_result["predicted_user"])
        self.assertEqual(
            event["result"]["recognition_score"], offline_result["recognition_score"]
        )
        self.assertEqual(event["result"]["probabilities"], offline_result["probabilities"])
        self.assertEqual(event["threshold"], metadata["threshold"])
        self.assertEqual(len(sequence), 50)

    def test_hardware_style_stream_uses_same_capture_and_recognizer(self) -> None:
        model, metadata = self._load_artifact("Random Split")
        sequence = validate_pressure_csv(SAMPLE_CSV)
        pressure = _FinitePressureSource(
            [frame.reshape(4, 4) for frame in sequence]
        )
        with tempfile.TemporaryDirectory() as output:
            events = self._run_service(
                pressure,
                model,
                metadata,
                Path(output),
                single_capture=True,
            )
            event = next(
                item for item in events if item["type"] == "recognition_result"
            )
            direct_result = recognize_csv(
                Path(event["raw_csv_path"]), model, metadata
            )
        self.assertEqual(event["frame_count"], 50)
        self.assertEqual(direct_result["status"], "OK")
        self.assertEqual(event["result"]["predicted_user"], direct_result["predicted_user"])
        self.assertEqual(
            event["result"]["recognition_score"], direct_result["recognition_score"]
        )
        self.assertEqual(event["acceptance"], direct_result["decision"])

    def test_short_sequence_is_rejected_without_recognition(self) -> None:
        model, metadata = self._load_artifact("Temporal Split")
        pressure = _FinitePressureSource(
            [np.zeros((4, 4), dtype=np.float32) for _ in range(12)]
        )
        with tempfile.TemporaryDirectory() as output:
            events = self._run_service(
                pressure,
                model,
                metadata,
                Path(output),
                single_capture=True,
            )
        event = next(item for item in events if item["type"] == "recognition_result")
        self.assertIsNone(event["result"])
        self.assertEqual(event["frame_count"], 12)
        self.assertIn("requires exactly 50", event["error"])

    def test_stopping_capture_discards_partial_frames_and_releases_source(self) -> None:
        model, metadata = self._load_artifact("Temporal Split")
        pressure = _FinitePressureSource(
            [np.zeros((4, 4), dtype=np.float32) for _ in range(50)],
            delay=0.01,
        )

        def cancel_after_three_frames(event, stop_event, cancel_event) -> None:
            if event["type"] == "frame" and event["frame_index"] == 3:
                cancel_event.set()
            elif event["type"] == "capture_cancelled":
                stop_event.set()

        with tempfile.TemporaryDirectory() as output:
            events = self._run_service(
                pressure,
                model,
                metadata,
                Path(output),
                single_capture=False,
                on_event=cancel_after_three_frames,
            )
            self.assertFalse(list(Path(output).rglob("*.csv")))

        self.assertTrue(pressure.closed)
        self.assertTrue(any(event["type"] == "capture_cancelled" for event in events))
        self.assertFalse(any(event["type"] == "recognition_result" for event in events))

    def test_invalid_csv_frame_count_is_rejected_by_replay_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.csv"
            columns = ["label", "frame_index", *[f"value_{i}" for i in range(16)]]
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(columns)
                for index in range(49):
                    writer.writerow(["test", index, *([0] * 16)])
            source = CsvReplayPressureSource(path, 0)
            with self.assertRaisesRegex(ValueError, "exactly 50x16"):
                source.open()

    def test_csv_missing_required_columns_is_reported_as_input_error(self) -> None:
        model, metadata = self._load_artifact("Temporal Split")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing_label.csv"
            columns = ["frame_index", *[f"value_{i}" for i in range(16)]]
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(columns)
                for index in range(50):
                    writer.writerow([index, *([0] * 16)])
            events = self._run_service(
                CsvReplayPressureSource(path, 0),
                model,
                metadata,
                Path(directory) / "records",
                single_capture=True,
            )
        error = next(item for item in events if item["type"] == "fatal_error")
        self.assertIn("CSV Replay could not load or validate", error["message"])

    def test_serial_open_failure_reports_error_and_closes(self) -> None:
        model, metadata = self._load_artifact("Temporal Split")
        pressure = _FailingPressureSource([])
        with tempfile.TemporaryDirectory() as output:
            events = self._run_service(
                pressure,
                model,
                metadata,
                Path(output),
                single_capture=False,
            )
        self.assertTrue(pressure.closed)
        self.assertTrue(any(event["type"] == "fatal_error" for event in events))


if __name__ == "__main__":
    unittest.main()
