from __future__ import annotations

from collections.abc import Callable
from threading import Event
from typing import Protocol

import numpy as np


class UltrasonicDistanceSource(Protocol):
    def read_distance_cm(self) -> float | None:
        """Return a distance in cm, or None when the read timed out."""

    def close(self) -> None:
        """Release hardware resources, if any."""


class PressureFrameSource(Protocol):
    def open(self) -> None:
        """Open the pressure sensor source."""

    def begin_capture(self) -> None:
        """Start a fresh capture without carrying frames over from a prior grip."""

    def read_frame(self, stop_event: Event) -> np.ndarray | None:
        """Return one 4x4 frame, or None when a serial read yielded no packet."""

    def close(self) -> None:
        """Release hardware resources, if any."""


EventSink = Callable[[dict], None]
