from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from AI.authentication.offline_rf_recognition.recognizer import (
    RecognitionError,
    recognize,
)

from .config import RealtimeConfig
from .grip_detector import GripState, PressureGripDetector
from .interfaces import EventSink, PressureFrameSource, UltrasonicDistanceSource
from .persistence import (
    CapturedFrame,
    append_record_event,
    create_record_id,
    save_raw_recording,
    utc_now_iso,
)
from .ultrasonic import GateEvent, OneShotUltrasonicGate


class RealtimeAuthenticationService:
    def __init__(
        self,
        config: RealtimeConfig,
        ultrasonic: UltrasonicDistanceSource,
        pressure: PressureFrameSource,
        model: Any,
    ) -> None:
        self._config = config
        self._ultrasonic = ultrasonic
        self._pressure = pressure
        self._model = model
        self._gate = OneShotUltrasonicGate(config)

    def run(self, stop_event, emit: EventSink) -> None:
        try:
            self._pressure.open()
            emit(
                {
                    "type": "status",
                    "pressure": getattr(self._pressure, "status_label", "Connected"),
                }
            )
            emit({"type": "status", "ultrasonic": "Ready"})

            while not stop_event.is_set():
                try:
                    distance_cm = self._ultrasonic.read_distance_cm()
                except Exception as error:
                    emit(
                        {
                            "type": "sensor_error",
                            "sensor": "ultrasonic",
                            "message": f"Ultrasonic read failed; trigger inhibited: {error}",
                        }
                    )
                    stop_event.wait(self._config.ultrasonic_read_interval_seconds)
                    continue

                try:
                    distance_cm = (
                        None if distance_cm is None else float(distance_cm)
                    )
                except (TypeError, ValueError):
                    distance_cm = None
                now = time.monotonic()
                gate_event = self._gate.update(distance_cm, now)
                distance_valid = (
                    distance_cm is not None
                    and math.isfinite(distance_cm)
                    and 0 < distance_cm <= self._config.ultrasonic_max_valid_distance_cm
                )
                emit(
                    {
                        "type": "telemetry",
                        "distance_cm": float(distance_cm) if distance_valid else None,
                        "trigger_distance_cm": self._config.ultrasonic_trigger_distance_cm,
                        "armed": self._gate.armed,
                        "gate_event": gate_event.value,
                    }
                )

                if gate_event is GateEvent.TRIGGERED:
                    self._capture(float(distance_cm), stop_event, emit)
                elif gate_event is GateEvent.REARMED:
                    emit({"type": "rearmed"})
                elif gate_event is GateEvent.INVALID:
                    emit(
                        {
                            "type": "sensor_warning",
                            "sensor": "ultrasonic",
                            "message": "Invalid or timed-out distance; no trigger was generated.",
                        }
                    )

                stop_event.wait(self._config.ultrasonic_read_interval_seconds)
        except Exception as error:
            emit({"type": "fatal_error", "message": f"Realtime service stopped: {error}"})
        finally:
            for name, device in (
                ("pressure", self._pressure),
                ("ultrasonic", self._ultrasonic),
            ):
                try:
                    device.close()
                except Exception as error:
                    emit(
                        {
                            "type": "sensor_error",
                            "sensor": name,
                            "message": f"Failed to close {name} resource: {error}",
                        }
                    )
            emit({"type": "status", "system": "Stopped"})

    def _capture(self, trigger_distance_cm: float, stop_event, emit: EventSink) -> None:
        record_id = create_record_id()
        collection_started_at = utc_now_iso()
        capture_started_monotonic = time.monotonic()
        detector = PressureGripDetector(self._config)
        frames: list[CapturedFrame] = []
        empty_reads = 0
        capture_error: str | None = None

        emit(
            {
                "type": "capture_started",
                "record_id": record_id,
                "trigger_distance_cm": trigger_distance_cm,
            }
        )
        try:
            self._pressure.begin_capture()
            while not stop_event.is_set():
                if time.monotonic() - capture_started_monotonic >= self._config.max_capture_seconds:
                    capture_error = "Capture timed out before a confirmed release."
                    break

                try:
                    frame = self._pressure.read_frame(stop_event)
                except StopIteration as error:
                    capture_error = str(error) or "Pressure source ended before release."
                    break

                if frame is None:
                    empty_reads += 1
                    continue

                values = np.asarray(frame, dtype=np.float32)
                if values.shape != (4, 4):
                    raise ValueError(
                        f"Pressure source returned shape {values.shape}; expected (4, 4)."
                    )
                if not np.isfinite(values).all():
                    raise ValueError("Pressure source returned NaN or infinite values.")

                captured_at = datetime.now(timezone.utc)
                elapsed = time.monotonic() - capture_started_monotonic
                frames.append(
                    CapturedFrame(
                        frame_index=len(frames),
                        values=values.copy(),
                        timestamp_utc=captured_at.isoformat(),
                        elapsed_seconds=elapsed,
                    )
                )
                grip_state = detector.update(values)
                emit(
                    {
                        "type": "frame",
                        "frame_index": len(frames),
                        "values": values.reshape(-1).astype(int).tolist(),
                        "grip_state": grip_state.value,
                        "delta_score": detector.last_delta_score,
                    }
                )
                if grip_state is GripState.RELEASED:
                    break
        except Exception as error:
            capture_error = f"Pressure capture failed: {error}"

        elapsed_capture = time.monotonic() - capture_started_monotonic
        raw_csv_path: Path | None = None
        result: dict[str, Any] | None = None
        outcome = "incomplete"
        inference_error = capture_error

        try:
            raw_csv_path = save_raw_recording(
                self._config.output_dir,
                record_id,
                frames,
            )
        except Exception as error:
            inference_error = f"Raw recording save failed: {error}"

        if stop_event.is_set() and inference_error is None:
            inference_error = "System stopped during pressure capture."
        elif not frames and inference_error is None:
            inference_error = "No valid pressure frames were collected."
        elif detector.state is not GripState.RELEASED and inference_error is None:
            inference_error = "No complete grip release was detected."
        elif len(frames) != 50 and inference_error is None:
            inference_error = (
                f"Collected {len(frames)} frames; the trained RF requires exactly 50. "
                "The raw recording was saved without padding, truncation, or resampling."
            )
        elif raw_csv_path is None and inference_error is None:
            inference_error = "No raw CSV was created; inference was not attempted."
        elif inference_error is None:
            try:
                inference_started = time.monotonic()
                result = recognize(
                    raw_csv_path,
                    self._model,
                    threshold=self._config.eer_threshold,
                )
                result["inference_seconds"] = time.monotonic() - inference_started
                outcome = result["acceptance"]
            except RecognitionError as error:
                inference_error = f"RF inference failed: {error}"

        record = {
            "record_id": record_id,
            "collection_started_at_utc": collection_started_at,
            "collection_finished_at_utc": utc_now_iso(),
            "trigger_distance_cm": trigger_distance_cm,
            "frame_count": len(frames),
            "capture_seconds": elapsed_capture,
            "empty_or_incomplete_packet_reads": empty_reads,
            "grip_state": detector.state.value,
            "raw_csv_path": str(raw_csv_path) if raw_csv_path else None,
            "predicted_identity": result["predicted_identity"] if result else None,
            "confidence": result["confidence"] if result else None,
            "threshold": self._config.eer_threshold,
            "acceptance": outcome if result else None,
            "probabilities": result["probabilities"] if result else None,
            "error": inference_error,
        }
        try:
            append_record_event(self._config.output_dir, record)
        except Exception as error:
            emit({"type": "persistence_error", "message": f"Could not append event log: {error}"})

        emit(
            {
                "type": "recognition_result",
                **record,
                "result": result,
                "display_status": (
                    "ACCEPT - 實驗門檻通過"
                    if outcome == "Accept"
                    else "拒絕辨識"
                    if outcome == "Reject"
                    else "未辨識：資料不完整或格式不符"
                ),
            }
        )
