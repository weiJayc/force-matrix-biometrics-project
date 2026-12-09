from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from AI.authentication.average_eer_offline_rf_recognizer.recognizer import (
    RecognitionError,
    recognize_csv,
    validate_pressure_csv,
)

from .config import FRAME_COUNT


def recognize_sequence(
    sequence: np.ndarray,
    model: RandomForestClassifier,
    metadata: dict[str, Any],
    recording_csv_path: Path,
) -> dict[str, Any]:
    """Run the Offline Recognizer on one validated, persisted 50x16 sequence."""
    try:
        values = np.asarray(sequence, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise RecognitionError(f"Pressure sequence is not numeric: {error}") from error

    expected_shape = (FRAME_COUNT, 16)
    if values.shape != expected_shape:
        raise RecognitionError(
            f"Pressure sequence must have shape {expected_shape}; got {values.shape}."
        )
    if not np.isfinite(values).all():
        raise RecognitionError("Pressure sequence contains NaN or infinite values.")

    csv_path = Path(recording_csv_path)
    saved_values = validate_pressure_csv(csv_path)
    if not np.array_equal(values, saved_values):
        raise RecognitionError(
            "Persisted recording does not match the collected pressure sequence."
        )
    return recognize_csv(csv_path, model, metadata)
