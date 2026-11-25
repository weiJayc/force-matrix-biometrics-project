from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from force_matrix_biometrics.profiles import HEATMAP_PROFILE

ULTRASONIC_TRIGGER_DISTANCE_CM = 10.0
ULTRASONIC_REARM_DISTANCE_CM = 20.0
ULTRASONIC_REARM_HOLD_SECONDS = 2.0
ULTRASONIC_READ_INTERVAL_SECONDS = 0.1
ULTRASONIC_MAX_VALID_DISTANCE_CM = 400.0

PRESSURE_PORT = HEATMAP_PROFILE.port
PRESSURE_BAUDRATE = HEATMAP_PROFILE.baudrate
PRESSURE_READ_TIMEOUT_SECONDS = 0.2

CONTACT_BASELINE_FRAMES = 5
CONTACT_DELTA_THRESHOLD = 20_000.0
RELEASE_DELTA_THRESHOLD = 10_000.0
CONTACT_CONFIRM_FRAMES = 2
RELEASE_CONFIRM_FRAMES = 3
MAX_CAPTURE_SECONDS = 30.0

EER_THRESHOLD = 0.650554
SIMULATION_FRAME_INTERVAL_SECONDS = 0.02


@dataclass(frozen=True)
class RealtimeConfig:
    pressure_port: str = PRESSURE_PORT
    pressure_baudrate: int = PRESSURE_BAUDRATE
    pressure_timeout_seconds: float = PRESSURE_READ_TIMEOUT_SECONDS
    ultrasonic_trigger_distance_cm: float = ULTRASONIC_TRIGGER_DISTANCE_CM
    ultrasonic_rearm_distance_cm: float = ULTRASONIC_REARM_DISTANCE_CM
    ultrasonic_rearm_hold_seconds: float = ULTRASONIC_REARM_HOLD_SECONDS
    ultrasonic_read_interval_seconds: float = ULTRASONIC_READ_INTERVAL_SECONDS
    ultrasonic_max_valid_distance_cm: float = ULTRASONIC_MAX_VALID_DISTANCE_CM
    contact_baseline_frames: int = CONTACT_BASELINE_FRAMES
    contact_delta_threshold: float = CONTACT_DELTA_THRESHOLD
    release_delta_threshold: float = RELEASE_DELTA_THRESHOLD
    contact_confirm_frames: int = CONTACT_CONFIRM_FRAMES
    release_confirm_frames: int = RELEASE_CONFIRM_FRAMES
    max_capture_seconds: float = MAX_CAPTURE_SECONDS
    eer_threshold: float = EER_THRESHOLD
    simulation_frame_interval_seconds: float = SIMULATION_FRAME_INTERVAL_SECONDS
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "records"
    )

    def __post_init__(self) -> None:
        if self.ultrasonic_trigger_distance_cm <= 0:
            raise ValueError("Ultrasonic trigger distance must be positive.")
        if self.ultrasonic_rearm_distance_cm <= self.ultrasonic_trigger_distance_cm:
            raise ValueError("Ultrasonic rearm distance must exceed trigger distance.")
        if self.ultrasonic_rearm_hold_seconds < 0:
            raise ValueError("Ultrasonic rearm hold duration cannot be negative.")
        if self.ultrasonic_read_interval_seconds <= 0:
            raise ValueError("Ultrasonic read interval must be positive.")
        if self.ultrasonic_max_valid_distance_cm <= 0:
            raise ValueError("Maximum valid ultrasonic distance must be positive.")
        if self.contact_baseline_frames < 1:
            raise ValueError("At least one baseline frame is required.")
        if self.release_delta_threshold >= self.contact_delta_threshold:
            raise ValueError("Release delta threshold must be below contact threshold.")
        if not 0 <= self.eer_threshold <= 1:
            raise ValueError("EER threshold must be between 0 and 1.")
