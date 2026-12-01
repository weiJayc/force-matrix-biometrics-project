from __future__ import annotations

import csv
import json
import math
import pickle
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from AI.authentication.offline_rf_recognition.recognizer import (
    FEATURE_COUNT,
    RecognitionError,
)
from AI.authentication.sequence_statistics_contact_gate_benchmark_live import (
    USERS,
    extract_dataset_statistics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = PACKAGE_ROOT / "models"
EXPERIMENT_ROOTS = {
    "Temporal Split": PROJECT_ROOT
    / "AI"
    / "authentication"
    / "eer_experiment_temporal_split_all_unknowns",
    "Random Split": PROJECT_ROOT
    / "AI"
    / "authentication"
    / "eer_experiment_random_split_all_unknowns",
}
FEATURE_PIPELINE = (
    "sequence_statistics_contact_gate_benchmark_live.extract_dataset_statistics"
)
EXPECTED_USERS = tuple(sorted(str(user) for user in USERS))
LOG_PATH = PROJECT_ROOT / "average_eer_offline_rf_recognizer_logs" / "recognition_log.jsonl"


def available_model_types() -> tuple[str, ...]:
    return tuple(EXPERIMENT_ROOTS)


def model_directory(model_type: str) -> Path:
    if model_type not in EXPERIMENT_ROOTS:
        raise RecognitionError(f"Unsupported model type: {model_type}")
    folder_name = "temporal_split" if model_type == "Temporal Split" else "random_split"
    return MODEL_ROOT / folder_name


def load_average_eer_result(model_type: str) -> dict[str, Any]:
    try:
        experiment_root = EXPERIMENT_ROOTS[model_type]
    except KeyError as error:
        raise RecognitionError(f"Unsupported model type: {model_type}") from error

    summary_path = experiment_root / "all_unknowns_average_eer_summary.csv"
    if not summary_path.is_file():
        raise RecognitionError(f"Average-curve EER summary is missing: {summary_path}")
    curve_path = experiment_root / "all_unknowns_average_eer_curve.csv"
    if not curve_path.is_file():
        raise RecognitionError(f"Average FAR/FRR curve is missing: {curve_path}")

    try:
        with summary_path.open("r", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    except (OSError, csv.Error) as error:
        raise RecognitionError(f"Could not read average-curve EER summary: {error}") from error
    if len(rows) != 1:
        raise RecognitionError(
            f"Average-curve EER summary must contain one row; found {len(rows)}."
        )

    row = rows[0]
    try:
        scenario_count = int(row["scenario_count"])
        eer = float(row["eer"])
        threshold = float(row["eer_threshold"])
        far = float(row["far_at_eer"])
        frr = float(row["frr_at_eer"])
        method = row["method"]
    except (KeyError, TypeError, ValueError) as error:
        raise RecognitionError(f"Average-curve EER summary is invalid: {error}") from error

    if scenario_count != 8:
        raise RecognitionError(
            f"Expected eight scenarios in the average-curve EER result; found {scenario_count}."
        )
    if method != "linear_interpolation":
        raise RecognitionError(
            f"Expected the experiment's interpolated curve intersection; found '{method}'."
        )
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in (eer, threshold, far, frr)):
        raise RecognitionError("Average-curve EER values must be finite values from 0 to 1.")
    if not math.isclose(far, eer, rel_tol=0.0, abs_tol=1e-10) or not math.isclose(
        frr, eer, rel_tol=0.0, abs_tol=1e-10
    ):
        raise RecognitionError("Saved average-curve EER does not match its FAR/FRR values.")

    try:
        with curve_path.open("r", newline="", encoding="utf-8-sig") as file:
            curve_reader = csv.DictReader(file)
            curve_columns = {"threshold", "mean_FAR", "mean_FRR", "scenario_count"}
            if not curve_reader.fieldnames or not curve_columns.issubset(
                curve_reader.fieldnames
            ):
                raise RecognitionError(
                    "Average FAR/FRR curve is missing required columns."
                )
            curve_rows = list(curve_reader)
    except (OSError, csv.Error) as error:
        raise RecognitionError(f"Could not read average FAR/FRR curve: {error}") from error
    if not curve_rows:
        raise RecognitionError("Average FAR/FRR curve contains no data rows.")

    try:
        curve_values = [
            (
                float(row["threshold"]),
                float(row["mean_FAR"]),
                float(row["mean_FRR"]),
                int(row["scenario_count"]),
            )
            for row in curve_rows
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise RecognitionError(f"Average FAR/FRR curve is invalid: {error}") from error
    if any(
        not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values[:3])
        or values[3] != scenario_count
        for values in curve_values
    ):
        raise RecognitionError(
            "Average FAR/FRR curve must contain finite values from 0 to 1 "
            "for all eight scenarios."
        )

    return {
        "scenario_count": scenario_count,
        "average_eer": eer,
        "threshold": threshold,
        "far_at_eer": far,
        "frr_at_eer": frr,
        "method": method,
        "source": str(summary_path.relative_to(PROJECT_ROOT).as_posix()),
        "curve_source": str(curve_path.relative_to(PROJECT_ROOT).as_posix()),
        "score_definition": "maximum class predict_proba probability",
        "acceptance_rule": "accept when recognition_score >= threshold",
    }


def load_model(model_type: str) -> tuple[RandomForestClassifier, dict[str, Any]]:
    directory = model_directory(model_type)
    model_path = directory / "random_forest_model.pkl"
    metadata_path = directory / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise RecognitionError(
            f"Saved {model_type} 8-class model is unavailable. "
            "Build the models with AI.authentication.average_eer_offline_rf_recognizer.train_models first."
        )

    try:
        bundle = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        ImportError,
        AttributeError,
        pickle.UnpicklingError,
    ) as error:
        raise RecognitionError(f"Could not load {model_type} model or metadata: {error}") from error

    if not isinstance(bundle, dict) or "model" not in bundle or "metadata" not in bundle:
        raise RecognitionError("Saved PKL is missing its model or metadata payload.")
    model = bundle["model"]
    if not isinstance(model, RandomForestClassifier):
        raise RecognitionError(
            f"Saved PKL contains {type(model).__name__}, not a RandomForestClassifier."
        )
    if bundle["metadata"] != metadata:
        raise RecognitionError("PKL metadata and metadata.json do not match.")

    expected_result = load_average_eer_result(model_type)
    expected_metadata = (
        metadata.get("model_type") == model_type
        and metadata.get("split_type") == model_type
        and metadata.get("users") == list(EXPECTED_USERS)
        and metadata.get("classes") == [str(label) for label in model.classes_]
        and metadata.get("feature_dimension") == FEATURE_COUNT
        and metadata.get("feature_pipeline") == FEATURE_PIPELINE
        and metadata.get("threshold_source") == expected_result["source"]
        and metadata.get("threshold_curve_source") == expected_result["curve_source"]
        and metadata.get("average_eer") == expected_result["average_eer"]
        and metadata.get("threshold") == expected_result["threshold"]
        and metadata.get("score_definition") == expected_result["score_definition"]
        and metadata.get("acceptance_rule") == expected_result["acceptance_rule"]
    )
    if not expected_metadata:
        raise RecognitionError("Saved model metadata does not match this split's configuration.")
    if len(model.classes_) != len(EXPECTED_USERS) or set(
        str(label) for label in model.classes_
    ) != set(EXPECTED_USERS):
        raise RecognitionError("Saved model does not contain all eight registered users.")
    if getattr(model, "n_features_in_", None) != FEATURE_COUNT:
        raise RecognitionError(
            f"Saved model expects {getattr(model, 'n_features_in_', 'unknown')} features; "
            f"expected {FEATURE_COUNT}."
        )
    if (
        model.n_estimators != 100
        or model.random_state != 42
        or model.class_weight is not None
        or model.n_jobs != -1
    ):
        raise RecognitionError("Saved Random Forest parameters differ from the experiment.")
    if not math.isclose(
        float(metadata.get("threshold", float("nan"))),
        expected_result["threshold"],
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RecognitionError("Saved threshold does not match the selected split's EER result.")

    return model, metadata


def _read_ground_truth_label(csv_path: Path) -> str | None:
    try:
        frame = pd.read_csv(csv_path, usecols=["label"])
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    labels = frame["label"].dropna().astype(str).str.strip().unique().tolist()
    if len(labels) != 1 or not labels[0]:
        return None
    return labels[0]


def validate_pressure_csv(csv_path: Path) -> np.ndarray:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise RecognitionError(f"CSV file does not exist: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise RecognitionError(f"Selected file is not a CSV: {csv_path.name}")

    try:
        frame = pd.read_csv(csv_path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise RecognitionError(f"Unable to read CSV: {error}") from error

    sensor_columns = [f"value_{index}" for index in range(16)]
    missing = [column for column in sensor_columns if column not in frame.columns]
    if missing:
        raise RecognitionError(
            f"CSV is missing pressure sensor columns: {', '.join(missing)}"
        )
    if len(frame) != 50:
        raise RecognitionError(
            f"CSV must contain exactly 50 Frames; found {len(frame)} rows."
        )

    sensor_frame = frame.loc[:, sensor_columns]
    if sensor_frame.shape != (50, 16):
        raise RecognitionError(
            f"CSV must contain 16 sensor values per frame; found shape {sensor_frame.shape}."
        )
    if sensor_frame.isna().to_numpy().any():
        raise RecognitionError("CSV contains an empty or NaN sensor value.")
    try:
        data = sensor_frame.apply(pd.to_numeric, errors="raise").to_numpy(
            dtype=np.float32
        )
    except (TypeError, ValueError) as error:
        raise RecognitionError(
            f"CSV contains a non-numeric sensor value: {error}"
        ) from error
    if not np.isfinite(data).all():
        raise RecognitionError("CSV contains infinite sensor values.")

    if "frame_index" in frame.columns:
        try:
            frame_index = pd.to_numeric(
                frame["frame_index"], errors="raise"
            ).to_numpy(dtype=np.int64)
        except (TypeError, ValueError) as error:
            raise RecognitionError(
                f"CSV contains an invalid frame_index value: {error}"
            ) from error
        if not np.array_equal(frame_index, np.arange(50)):
            raise RecognitionError(
                "frame_index must contain exactly 0 through 49 in frame order."
            )
    return data


def recognize_csv(
    csv_path: Path,
    model: RandomForestClassifier,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    csv_path = Path(csv_path)
    base = {
        "csv_file": csv_path.name,
        "csv_path": str(csv_path.resolve()),
        "model_type": metadata["model_type"],
        "threshold": float(metadata["threshold"]),
    }
    try:
        raw_data = validate_pressure_csv(csv_path)
        features = extract_dataset_statistics(raw_data[np.newaxis, :, :])
        if features.shape != (1, FEATURE_COUNT):
            raise RecognitionError(
                f"Feature extraction returned {features.shape}; expected (1, {FEATURE_COUNT})."
            )
        if not np.isfinite(features).all():
            raise RecognitionError("Feature extraction produced a non-finite value.")

        predicted = str(model.predict(features)[0])
        probabilities = {
            str(class_name): float(probability)
            for class_name, probability in zip(
                model.classes_.tolist(),
                model.predict_proba(features)[0],
            )
        }
        score = probabilities[predicted]
        accepted = score >= float(metadata["threshold"])
        true_label = _read_ground_truth_label(csv_path)
        classes = set(str(label) for label in model.classes_)
        if true_label in classes:
            label_role = "Registered"
        elif true_label is None:
            label_role = "Unavailable"
        else:
            label_role = "Outside registered classes"

        return {
            **base,
            "status": "OK",
            "predicted_user": predicted,
            "recognition_score": score,
            "decision": "Accept" if accepted else "Reject",
            "verification_result": (
                f"Accepted candidate: {predicted}" if accepted else "Rejected"
            ),
            "probabilities": sorted(
                probabilities.items(), key=lambda item: item[1], reverse=True
            ),
            "true_label": true_label,
            "label_role": label_role,
            "error": None,
        }
    except RecognitionError as error:
        return {
            **base,
            "status": "Error",
            "predicted_user": None,
            "recognition_score": None,
            "decision": None,
            "verification_result": "Not evaluated",
            "probabilities": [],
            "true_label": None,
            "label_role": "Unavailable",
            "error": str(error),
        }
    except (OSError, ValueError, TypeError) as error:
        return {
            **base,
            "status": "Error",
            "predicted_user": None,
            "recognition_score": None,
            "decision": None,
            "verification_result": "Not evaluated",
            "probabilities": [],
            "true_label": None,
            "label_role": "Unavailable",
            "error": f"Could not recognize CSV: {error}",
        }


def recognize_many(
    csv_paths: tuple[Path, ...] | list[Path],
    model: RandomForestClassifier,
    metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results = [recognize_csv(Path(path), model, metadata) for path in csv_paths]
    processed = [row for row in results if row["status"] == "OK"]
    registered = [row for row in processed if row["label_role"] == "Registered"]
    unknown = [
        row for row in processed if row["label_role"] == "Outside registered classes"
    ]
    correct_registered = [
        row
        for row in registered
        if row["decision"] == "Accept" and row["predicted_user"] == row["true_label"]
    ]
    correct_unknown_rejections = [
        row for row in unknown if row["decision"] == "Reject"
    ]
    scored = registered + unknown
    return results, {
        "total": len(results),
        "processed": len(processed),
        "errors": len(results) - len(processed),
        "accepted": sum(row["decision"] == "Accept" for row in processed),
        "rejected": sum(row["decision"] == "Reject" for row in processed),
        "registered_labeled": len(registered),
        "correct_registered_accepts": len(correct_registered),
        "unknown_labeled": len(unknown),
        "correct_unknown_rejections": len(correct_unknown_rejections),
        "labeled_decision_accuracy": (
            (len(correct_registered) + len(correct_unknown_rejections)) / len(scored)
            if scored
            else None
        ),
    }


def append_batch_log(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    metadata: dict[str, Any],
    log_path: Path = LOG_PATH,
) -> Path:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "model_type": metadata["model_type"],
        "average_eer": metadata["average_eer"],
        "threshold": metadata["threshold"],
        "results": results,
        "summary": summary,
    }
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return log_path
