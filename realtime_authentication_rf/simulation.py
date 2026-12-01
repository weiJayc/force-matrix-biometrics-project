from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from AI.authentication.average_eer_offline_rf_recognizer.recognizer import load_model
from realtime_authentication.pressure_sources import CsvReplayPressureSource

from .config import RECORDS_DIR, RealtimeRFConfig, build_realtime_config
from .service import RealtimeRFAuthenticationService


def run_csv_replay(
    csv_path: Path,
    model_type: str,
    output_dir: Path = RECORDS_DIR,
    config: RealtimeRFConfig | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    model, metadata = load_model(model_type)
    runtime_config = build_realtime_config(
        metadata,
        base=config,
        output_dir=Path(output_dir),
    )
    pressure = CsvReplayPressureSource(
        Path(csv_path),
        runtime_config.simulation_frame_interval_seconds,
    )
    service = RealtimeRFAuthenticationService(
        runtime_config,
        pressure,
        model,
        metadata,
    )
    stop_event = threading.Event()
    start_event = threading.Event()
    start_event.set()
    cancel_capture_event = threading.Event()
    events: list[dict[str, Any]] = []

    worker = threading.Thread(
        target=service.run,
        args=(
            stop_event,
            start_event,
            cancel_capture_event,
            events.append,
            True,
        ),
        daemon=True,
    )
    worker.start()
    worker.join(timeout_seconds or runtime_config.max_capture_seconds + 5.0)
    if worker.is_alive():
        stop_event.set()
        cancel_capture_event.set()
        worker.join(2.0)
        raise TimeoutError("Realtime RF CSV replay did not finish in time.")

    results = [event for event in events if event["type"] == "recognition_result"]
    if results:
        return results[-1]
    failures = [
        event.get("message", "Unknown realtime service error.")
        for event in events
        if event["type"] in {"fatal_error", "sensor_error", "persistence_error"}
    ]
    raise RuntimeError(
        "CSV replay ended without a recognition result: "
        + ("; ".join(failures) if failures else "no complete sequence was collected.")
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Replay a 50x16 CSV through the realtime RF recognizer."
    )
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--model-type",
        choices=("Temporal Split", "Random Split"),
        default="Temporal Split",
    )
    parser.add_argument("--output-dir", type=Path, default=RECORDS_DIR)
    args = parser.parse_args()
    event = run_csv_replay(
        args.csv_path,
        args.model_type,
        output_dir=args.output_dir,
    )
    print(
        {
            key: event.get(key)
            for key in (
                "record_id",
                "model_type",
                "frame_count",
                "predicted_identity",
                "confidence",
                "threshold",
                "acceptance",
                "raw_csv_path",
                "error",
            )
        }
    )


if __name__ == "__main__":
    main()
