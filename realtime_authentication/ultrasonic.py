from __future__ import annotations

import math
import threading
from enum import Enum

from .config import RealtimeConfig


class GateEvent(str, Enum):
    WAITING = "waiting"
    TRIGGERED = "triggered"
    REARMED = "rearmed"
    INVALID = "invalid"


class OneShotUltrasonicGate:
    def __init__(self, config: RealtimeConfig) -> None:
        self._config = config
        self._armed = True
        self._far_since: float | None = None

    @property
    def armed(self) -> bool:
        return self._armed

    def update(self, distance_cm: float | None, now: float) -> GateEvent:
        if distance_cm is None:
            self._far_since = None
            return GateEvent.INVALID
        if (
            not math.isfinite(distance_cm)
            or distance_cm <= 0
            or distance_cm > self._config.ultrasonic_max_valid_distance_cm
        ):
            self._far_since = None
            return GateEvent.INVALID

        if self._armed:
            if distance_cm <= self._config.ultrasonic_trigger_distance_cm:
                self._armed = False
                self._far_since = None
                return GateEvent.TRIGGERED
            return GateEvent.WAITING

        if distance_cm < self._config.ultrasonic_rearm_distance_cm:
            self._far_since = None
            return GateEvent.WAITING

        if self._far_since is None:
            self._far_since = now
            return GateEvent.WAITING

        if now - self._far_since >= self._config.ultrasonic_rearm_hold_seconds:
            self._armed = True
            self._far_since = None
            return GateEvent.REARMED
        return GateEvent.WAITING


class ManualUltrasonicSimulator:
    def __init__(
        self,
        near_distance_cm: float = 5.0,
        far_distance_cm: float = 50.0,
    ) -> None:
        self._near_distance_cm = near_distance_cm
        self._far_distance_cm = far_distance_cm
        self._near = False
        self._lock = threading.Lock()

    @property
    def person_near(self) -> bool:
        with self._lock:
            return self._near

    def set_person_near(self, near: bool) -> None:
        with self._lock:
            self._near = near

    def read_distance_cm(self) -> float:
        with self._lock:
            return self._near_distance_cm if self._near else self._far_distance_cm

    def close(self) -> None:
        return None
