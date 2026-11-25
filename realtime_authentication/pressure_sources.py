from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import serial

from force_matrix_biometrics.profiles import HEATMAP_PROFILE
from force_matrix_biometrics.serial_io import open_serial, packet_to_grid, read_one_packet

from .config import RealtimeConfig
from .interfaces import PressureFrameSource
from AI.data_loader import load_csv


class SerialPressureSource:
    """Single-owner reader for the existing AA 01 pressure stream."""

    def __init__(self, config: RealtimeConfig) -> None:
        self._profile = replace(
            HEATMAP_PROFILE,
            port=config.pressure_port,
            baudrate=config.pressure_baudrate,
            timeout=config.pressure_timeout_seconds,
        )
        self._serial: serial.Serial | None = None

    @property
    def status_label(self) -> str:
        return "Serial connected"

    def open(self) -> None:
        if self._serial is not None and self._serial.is_open:
            return
        self._serial = open_serial(self._profile)

    def begin_capture(self) -> None:
        if self._serial is None or not self._serial.is_open:
            raise RuntimeError("Pressure serial source is not connected.")
        self._serial.reset_input_buffer()

    def read_frame(self, stop_event: Event) -> np.ndarray | None:
        if stop_event.is_set():
            return None
        if self._serial is None or not self._serial.is_open:
            raise RuntimeError("Pressure serial source is not connected.")
        packet = read_one_packet(self._serial, self._profile)
        if packet is None:
            return None
        frame = packet_to_grid(packet, self._profile)
        if frame.shape != (4, 4):
            raise ValueError(f"Pressure packet decoded to unexpected shape {frame.shape}.")
        return np.asarray(frame, dtype=np.float32)

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None


class CsvReplayPressureSource:
    """Replay one existing 50x16 recording as simulated sensor frames."""

    def __init__(self, csv_path: Path, frame_interval_seconds: float) -> None:
        self._csv_path = Path(csv_path)
        self._frame_interval_seconds = frame_interval_seconds
        self._frames: np.ndarray | None = None
        self._index = 0

    @property
    def status_label(self) -> str:
        return "CSV replay (simulated)"

    def open(self) -> None:
        data, _ = load_csv(self._csv_path)
        if data.shape != (50, 16):
            raise ValueError(
                f"Replay CSV must contain exactly 50x16 sensor values; got {data.shape}."
            )
        if not np.isfinite(data).all():
            raise ValueError("Replay CSV contains non-finite sensor values.")
        self._frames = np.asarray(data, dtype=np.float32).reshape(50, 4, 4)

    def begin_capture(self) -> None:
        if self._frames is None:
            raise RuntimeError("Replay pressure source is not open.")
        self._index = 0

    def read_frame(self, stop_event: Event) -> np.ndarray | None:
        if stop_event.wait(self._frame_interval_seconds):
            return None
        if self._frames is None:
            raise RuntimeError("Replay pressure source is not open.")
        if self._index >= len(self._frames):
            raise StopIteration("Replay CSV has no more pressure frames.")
        frame = self._frames[self._index].copy()
        self._index += 1
        return frame

    def close(self) -> None:
        self._frames = None


def estimate_serial_minimum_frame_interval_seconds(packet_size: int = 35, baudrate: int = 115200) -> float:
    """Return the UART 8N1 wire-time lower bound, not an observed sensor rate."""
    if packet_size <= 0 or baudrate <= 0:
        raise ValueError("Packet size and baud rate must be positive.")
    return packet_size * 10 / baudrate
