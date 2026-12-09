from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .config import RealtimeConfig
from .grip_detector import GripState, PressureGripDetector
from .simulation import run_replay_simulation
from .ultrasonic import GateEvent, OneShotUltrasonicGate


class UltrasonicGateTests(unittest.TestCase):
    def test_invalid_readings_do_not_trigger_and_near_is_one_shot(self) -> None:
        config = replace(RealtimeConfig(), ultrasonic_rearm_hold_seconds=1.0)
        gate = OneShotUltrasonicGate(config)

        for value in (None, float("nan"), 0.0, -1.0, 401.0):
            self.assertEqual(gate.update(value, 0.0), GateEvent.INVALID)
        self.assertEqual(gate.update(10.0, 0.1), GateEvent.TRIGGERED)
        self.assertEqual(gate.update(5.0, 0.2), GateEvent.WAITING)
        self.assertEqual(gate.update(20.0, 1.0), GateEvent.WAITING)
        self.assertEqual(gate.update(20.0, 1.99), GateEvent.WAITING)
        self.assertEqual(gate.update(20.0, 2.0), GateEvent.REARMED)
        self.assertEqual(gate.update(10.0, 2.1), GateEvent.TRIGGERED)


class PressureGripDetectorTests(unittest.TestCase):
    def test_contact_and_release_use_hysteresis_without_mutating_input(self) -> None:
        config = RealtimeConfig()
        detector = PressureGripDetector(config)
        baseline = np.full((4, 4), 5000, dtype=np.float32)
        pressed = np.full((4, 4), 8000, dtype=np.float32)
        released = baseline.copy()

        for _ in range(config.contact_baseline_frames):
            detector.update(baseline)
        self.assertTrue(detector.baseline_ready)
        self.assertEqual(detector.state, GripState.NO_CONTACT)

        self.assertEqual(detector.update(pressed), GripState.NO_CONTACT)
        self.assertEqual(detector.update(pressed), GripState.CONTACT)
        for _ in range(config.release_confirm_frames - 1):
            self.assertEqual(detector.update(released), GripState.CONTACT)
        self.assertEqual(detector.update(released), GripState.RELEASED)
        np.testing.assert_array_equal(pressed, np.full((4, 4), 8000, dtype=np.float32))


class RealtimeReplayIntegrationTests(unittest.TestCase):
    def test_exact_50_frame_record_reaches_existing_rf_model(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        csv_path = (
            project_root
            / "dataset"
            / "666"
            / "20261030_164316_048638.csv"
        )
        config = replace(
            RealtimeConfig(),
            simulation_frame_interval_seconds=0.001,
            ultrasonic_read_interval_seconds=0.005,
            ultrasonic_rearm_hold_seconds=0.01,
            max_capture_seconds=3.0,
        )

        with tempfile.TemporaryDirectory() as output:
            event = run_replay_simulation(csv_path, Path(output), config, 5.0)
            raw_csv_exists = Path(event["raw_csv_path"]).is_file()

        self.assertEqual(event["frame_count"], 50)
        self.assertEqual(event["predicted_identity"], "666")
        self.assertEqual(event["acceptance"], "Accept")
        self.assertGreaterEqual(event["confidence"], config.eer_threshold)
        self.assertTrue(raw_csv_exists)

    def test_non_50_frame_release_is_saved_without_rf_inference(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        csv_path = (
            project_root
            / "dataset"
            / "666"
            / "20260930_151031_190074.csv"
        )
        config = replace(
            RealtimeConfig(),
            simulation_frame_interval_seconds=0.001,
            ultrasonic_read_interval_seconds=0.005,
            ultrasonic_rearm_hold_seconds=0.01,
            max_capture_seconds=3.0,
        )

        with tempfile.TemporaryDirectory() as output:
            event = run_replay_simulation(csv_path, Path(output), config, 5.0)
            raw_csv_exists = Path(event["raw_csv_path"]).is_file()

        self.assertEqual(event["frame_count"], 35)
        self.assertIsNone(event["predicted_identity"])
        self.assertIn("exactly 50", event["error"])
        self.assertTrue(raw_csv_exists)


if __name__ == "__main__":
    unittest.main()
