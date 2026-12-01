from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from force_matrix_biometrics.profiles import HEATMAP_PROFILE

RECORDS_DIR = Path(__file__).resolve().parent / "records"
FRAME_COUNT = 50
SIMULATION_FRAME_INTERVAL_SECONDS = 0.02
MAX_CAPTURE_SECONDS = 30.0
PRESSURE_TIMEOUT_SECONDS = 0.2


@dataclass(frozen=True)
class RealtimeRFConfig:
    eer_threshold: float
    pressure_port: str = HEATMAP_PROFILE.port
    pressure_baudrate: int = HEATMAP_PROFILE.baudrate
    pressure_timeout_seconds: float = PRESSURE_TIMEOUT_SECONDS
    simulation_frame_interval_seconds: float = SIMULATION_FRAME_INTERVAL_SECONDS
    max_capture_seconds: float = MAX_CAPTURE_SECONDS
    output_dir: Path = RECORDS_DIR
    frame_count: int = FRAME_COUNT

    def __post_init__(self) -> None:
        if not 0.0 <= self.eer_threshold <= 1.0:
            raise ValueError("Model threshold must be between 0 and 1.")
        if self.pressure_timeout_seconds <= 0:
            raise ValueError("Pressure serial timeout must be positive.")
        if self.simulation_frame_interval_seconds < 0:
            raise ValueError("CSV replay interval cannot be negative.")
        if self.max_capture_seconds <= 0:
            raise ValueError("Maximum capture duration must be positive.")
        if self.frame_count != FRAME_COUNT:
            raise ValueError("The RF model requires exactly 50 frames.")


def build_realtime_config(
    metadata: dict[str, Any],
    base: RealtimeRFConfig | None = None,
    output_dir: Path = RECORDS_DIR,
) -> RealtimeRFConfig:
    threshold = float(metadata["threshold"])
    return replace(
        base or RealtimeRFConfig(eer_threshold=threshold),
        eer_threshold=threshold,
        output_dir=Path(output_dir),
    )
