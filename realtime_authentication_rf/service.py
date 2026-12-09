from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from AI.authentication.average_eer_offline_rf_recognizer.recognizer import (
    RecognitionError,
)
from realtime_authentication.interfaces import EventSink, PressureFrameSource
from realtime_authentication.persistence import (
    CapturedFrame,
    append_record_event,
    create_record_id,
    save_raw_recording,
    utc_now_iso,
)

from .config import RealtimeRFConfig
from .recognizer import recognize_sequence


class RealtimeRFAuthenticationService:
    def __init__(
        self,
        config: RealtimeRFConfig,
        pressure: PressureFrameSource,
        model: Any,
        metadata: dict[str, Any],
    ) -> None:
        if not math.isclose(
            config.eer_threshold,
            float(metadata["threshold"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Realtime config threshold does not match model metadata.")
        self._config = config
        self._pressure = pressure
        self._model = model
        self._metadata = metadata

    def run(
        self,
        stop_event,
        start_event,
        cancel_capture_event,
        emit: EventSink,
        single_capture: bool = False,
    ) -> None:
        try:
            self._pressure.open()
            emit(
                {
                    "type": "status",
                    "pressure": getattr(self._pressure, "status_label", "Connected"),
                    "recognition": "Waiting",
                }
            )
            while not stop_event.is_set():
                if cancel_capture_event.is_set() and not start_event.is_set():
                    cancel_capture_event.clear()
                    emit(
                        {
                            "type": "capture_cancelled",
                            "frame_count": 0,
                            "message": "Capture cancelled; incomplete frames discarded.",
                        }
                    )
                    if single_capture:
                        break
                    continue
                if not start_event.wait(0.05):
                    continue
                start_event.clear()
                if cancel_capture_event.is_set():
                    cancel_capture_event.clear()
                    emit(
                        {
                            "type": "capture_cancelled",
                            "frame_count": 0,
                            "message": "Capture cancelled; incomplete frames discarded.",
                        }
                    )
                    if single_capture:
                        break
                    continue

                capture_status = self._capture(
                    stop_event,
                    cancel_capture_event,
                    emit,
                )
                if single_capture:
                    break
                if capture_status == "sensor_error":
                    break
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            source_name = getattr(self._pressure, "status_label", "Pressure source")
            message = (
                f"CSV Replay could not load or validate the selected file: {error}"
                if "CSV" in source_name
                else f"Realtime system stopped: {error}"
            )
            emit(
                {
                    "type": "fatal_error",
                    "message": message,
                }
            )
        finally:
            try:
                self._pressure.close()
            except (OSError, RuntimeError, ValueError) as error:
                emit(
                    {
                        "type": "sensor_error",
                        "sensor": "pressure",
                        "message": f"Failed to close pressure source: {error}",
                    }
                )
            emit(
                {
                    "type": "status",
                    "system": "Disconnected",
                    "pressure": "Disconnected",
                    "recognition": "Disconnected",
                }
            )

    def _capture(self, stop_event, cancel_capture_event, emit: EventSink) -> str:
        record_id = create_record_id()
        collection_started_at = utc_now_iso()
        capture_started = time.monotonic()
        frames: list[CapturedFrame] = []
        empty_reads = 0
        capture_error: str | None = None

        emit(
            {
                "type": "capture_started",
                "record_id": record_id,
                "frame_count": 0,
                "source": getattr(self._pressure, "status_label", "Pressure source"),
            }
        )
        try:
            self._pressure.begin_capture()
            while len(frames) < self._config.frame_count:
                if stop_event.is_set() or cancel_capture_event.is_set():
                    frames.clear()
                    emit(
                        {
                            "type": "capture_cancelled",
                            "frame_count": 0,
                            "message": "Capture cancelled; incomplete frames discarded.",
                        }
                    )
                    cancel_capture_event.clear()
                    return "cancelled"
                if time.monotonic() - capture_started >= self._config.max_capture_seconds:
                    capture_error = (
                        f"Capture timed out after {len(frames)} of "
                        f"{self._config.frame_count} frames."
                    )
                    break
                try:
                    frame = self._pressure.read_frame(cancel_capture_event)
                except StopIteration as error:
                    source_message = str(error) or "Pressure source ended."
                    capture_error = (
                        f"{source_message} Collected {len(frames)} of "
                        f"{self._config.frame_count} frames; the RF model requires "
                        f"exactly {self._config.frame_count}."
                    )
                    break
                except (OSError, RuntimeError, ValueError) as error:
                    capture_error = f"Pressure capture failed: {error}"
                    break

                if frame is None:
                    empty_reads += 1
                    cancel_capture_event.wait(0.005)
                    continue

                values = np.asarray(frame, dtype=np.float32)
                if values.shape != (4, 4):
                    capture_error = (
                        f"Pressure source returned shape {values.shape}; expected (4, 4)."
                    )
                    break
                if not np.isfinite(values).all():
                    capture_error = "Pressure source returned NaN or infinite values."
                    break

                frames.append(
                    CapturedFrame(
                        frame_index=len(frames),
                        values=values.copy(),
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.monotonic() - capture_started,
                    )
                )
                emit(
                    {
                        "type": "frame",
                        "frame_index": len(frames),
                        "target_frame_count": self._config.frame_count,
                        "values": values.reshape(-1).astype(int).tolist(),
                    }
                )
        except (OSError, RuntimeError, ValueError) as error:
            capture_error = f"Pressure capture failed: {error}"

        if len(frames) == self._config.frame_count:
            cancel_capture_event.clear()
            emit(
                {
                    "type": "recognizing",
                    "frame_count": self._config.frame_count,
                }
            )
        elif stop_event.is_set() or cancel_capture_event.is_set():
            frames.clear()
            emit(
                {
                    "type": "capture_cancelled",
                    "frame_count": 0,
                    "message": "Capture cancelled; incomplete frames discarded.",
                }
            )
            cancel_capture_event.clear()
            return "cancelled"

        if capture_error is None and len(frames) != self._config.frame_count:
            capture_error = (
                f"Collected {len(frames)} frames; the RF model requires exactly "
                f"{self._config.frame_count}."
            )

        raw_csv_path: Path | None = None
        result: dict[str, Any] | None = None
        outcome: str | None = None
        if capture_error is None:
            try:
                raw_csv_path = save_raw_recording(
                    self._config.output_dir,
                    record_id,
                    frames,
                )
                if raw_csv_path is None:
                    capture_error = "No raw CSV was created; inference was not attempted."
                else:
                    sequence = np.stack(
                        [frame.values.reshape(-1) for frame in frames]
                    ).astype(np.float32, copy=False)
                    result = recognize_sequence(
                        sequence,
                        self._model,
                        self._metadata,
                        raw_csv_path,
                    )
                    if result["status"] != "OK":
                        capture_error = f"RF inference failed: {result['error']}"
                        result = None
                    else:
                        outcome = result["decision"]
            except (OSError, ValueError, RecognitionError) as error:
                capture_error = f"RF inference or recording failed: {error}"

        record = {
            "record_id": record_id,
            "model_type": self._metadata["model_type"],
            "collection_started_at_utc": collection_started_at,
            "collection_finished_at_utc": utc_now_iso(),
            "frame_count": len(frames),
            "capture_seconds": time.monotonic() - capture_started,
            "empty_or_incomplete_packet_reads": empty_reads,
            "raw_csv_path": str(raw_csv_path) if raw_csv_path else None,
            "predicted_identity": result["predicted_user"] if result else None,
            "confidence": result["recognition_score"] if result else None,
            "threshold": float(self._metadata["threshold"]),
            "acceptance": outcome,
            "probabilities": result["probabilities"] if result else None,
            "error": capture_error,
        }
        try:
            append_record_event(self._config.output_dir, record)
        except (OSError, TypeError, ValueError) as error:
            emit(
                {
                    "type": "persistence_error",
                    "message": f"Could not append event log: {error}",
                }
            )

        emit(
            {
                "type": "recognition_result",
                **record,
                "result": result,
                "display_status": (
                    f"ACCEPT - threshold passed; candidate {result['predicted_user']}"
                    if outcome == "Accept" and result is not None
                    else "拒絕辨識"
                    if outcome == "Reject"
                    else "未辨識：需完整 50 幀"
                ),
            }
        )
        cancel_capture_event.clear()
        return "sensor_error" if capture_error and "Pressure capture failed" in capture_error else "complete"
