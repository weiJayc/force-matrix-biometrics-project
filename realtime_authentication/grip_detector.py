from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .config import RealtimeConfig


class GripState(str, Enum):
    NO_CONTACT = "NO_CONTACT"
    CONTACT = "CONTACT"
    RELEASED = "RELEASED"


@dataclass
class PressureGripDetector:
    config: RealtimeConfig
    _baseline_samples: list[np.ndarray] = field(default_factory=list)
    _baseline: np.ndarray | None = None
    _contact_count: int = 0
    _release_count: int = 0
    _state: GripState = GripState.NO_CONTACT
    last_delta_score: float | None = None

    @property
    def state(self) -> GripState:
        return self._state

    @property
    def baseline_ready(self) -> bool:
        return self._baseline is not None

    def update(self, frame: np.ndarray) -> GripState:
        values = np.asarray(frame, dtype=np.float32)
        if values.shape != (4, 4):
            raise ValueError(f"Expected pressure frame shape (4, 4), got {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError("Pressure frame contains NaN or infinite values.")

        if self._baseline is None:
            self._baseline_samples.append(values.copy())
            if len(self._baseline_samples) >= self.config.contact_baseline_frames:
                self._baseline = np.mean(
                    self._baseline_samples[: self.config.contact_baseline_frames],
                    axis=0,
                    dtype=np.float32,
                )
            return self._state

        positive_delta = np.maximum(values - self._baseline, 0.0)
        self.last_delta_score = float(np.sum(positive_delta))

        if self._state is GripState.NO_CONTACT:
            if self.last_delta_score >= self.config.contact_delta_threshold:
                self._contact_count += 1
            else:
                self._contact_count = 0
            if self._contact_count >= self.config.contact_confirm_frames:
                self._state = GripState.CONTACT
                self._release_count = 0
            return self._state

        if self._state is GripState.CONTACT:
            if self.last_delta_score <= self.config.release_delta_threshold:
                self._release_count += 1
            else:
                self._release_count = 0
            if self._release_count >= self.config.release_confirm_frames:
                self._state = GripState.RELEASED

        return self._state
