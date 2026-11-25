from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import threading
import time
from typing import Any

from AI.authentication.offline_rf_recognition.recognizer import load_model

from .config import RealtimeConfig
from .pressure_sources import CsvReplayPressureSource
from .service import RealtimeAuthenticationService
from .ultrasonic import ManualUltrasonicSimulator


def run_replay_simulation(
    csv_path: Path,
    output_dir: Path,
    config: RealtimeConfig | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    config = config or RealtimeConfig()
    config = replace(config, output_dir=Path(output_dir))
    ultrasonic = ManualUltrasonicSimulator()
    ultrasonic.set_person_near(True)
    pressure = CsvReplayPressureSource(
        csv_path,
        config.simulation_frame_interval_seconds,
    )
    model = load_model()
    service = RealtimeAuthenticationService(config, ultrasonic, pressure, model)
    stop_event = threading.Event()
    events: list[dict[str, Any]] = []

    def handle_event(event: dict[str, Any]) -> None:
        events.append(event)
        if event["type"] == "recognition_result":
            ultrasonic.set_person_near(False)
        elif event["type"] == "rearmed":
            stop_event.set()

    worker = threading.Thread(
        target=service.run,
        args=(stop_event, handle_event),
        daemon=True,
    )
    worker.start()
    wait_seconds = timeout_seconds or (
        config.max_capture_seconds + config.ultrasonic_rearm_hold_seconds + 5.0
    )
    worker.join(wait_seconds)
    if worker.is_alive():
        stop_event.set()
        worker.join(2.0)
        raise TimeoutError("Realtime replay simulation did not finish in time.")

    result_events = [
        event for event in events if event["type"] == "recognition_result"
    ]
    if not result_events:
        failures = [
            event.get("message", "Unknown realtime service error.")
            for event in events
            if event["type"] in {"fatal_error", "sensor_error", "persistence_error"}
        ]
        raise RuntimeError(
            "Simulation completed without a recognition result: "
            + ("; ".join(failures) if failures else "no complete grip was detected.")
        )
    return result_events[-1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay an existing 50x16 CSV through the realtime prototype."
    )
    parser.add_argument("csv_path", type=Path, help="Existing dataset CSV to replay")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "records",
        help="Separate directory for simulation recordings and event logs",
    )
    args = parser.parse_args()

    result_event = run_replay_simulation(args.csv_path, args.output_dir)
    record = {
        key: result_event.get(key)
        for key in (
            "record_id",
            "frame_count",
            "trigger_distance_cm",
            "predicted_identity",
            "confidence",
            "threshold",
            "acceptance",
            "raw_csv_path",
            "error",
        )
    }
    print(record)


if __name__ == "__main__":
    main()
