from __future__ import annotations

import csv
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    frame_index: int
    values: np.ndarray
    timestamp_utc: str
    elapsed_seconds: float


_LOG_LOCK = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_record_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]


def save_raw_recording(
    output_dir: Path,
    record_id: str,
    frames: list[CapturedFrame],
) -> Path | None:
    if not frames:
        return None

    recording_dir = Path(output_dir) / "recordings"
    recording_dir.mkdir(parents=True, exist_ok=True)
    csv_path = recording_dir / f"{record_id}.csv"
    fieldnames = [
        "label",
        "frame_index",
        *[f"value_{index}" for index in range(16)],
        "timestamp_utc",
        "elapsed_seconds",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for frame in frames:
            values = np.asarray(frame.values)
            if values.shape != (4, 4):
                raise ValueError(
                    f"Cannot persist frame {frame.frame_index}: expected (4, 4), got {values.shape}."
                )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Cannot persist frame {frame.frame_index}: non-finite sensor value."
                )
            row: dict[str, Any] = {
                "label": "realtime_unlabeled",
                "frame_index": frame.frame_index,
                "timestamp_utc": frame.timestamp_utc,
                "elapsed_seconds": f"{frame.elapsed_seconds:.6f}",
            }
            row.update(
                {
                    f"value_{index}": int(value)
                    for index, value in enumerate(values.reshape(-1))
                }
            )
            writer.writerow(row)
    return csv_path


def append_record_event(output_dir: Path, record: dict[str, Any]) -> Path:
    event_dir = Path(output_dir)
    event_dir.mkdir(parents=True, exist_ok=True)
    log_path = event_dir / "recognition_events.jsonl"
    with _LOG_LOCK:
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path
