from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from AI.authentication.offline_rf_recognition.recognizer import (
    FEATURE_COUNT,
    RecognitionError,
    validate_csv,
)
from AI.authentication.sequence_statistics_contact_gate_benchmark_live import (
    extract_dataset_statistics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = {
    "Temporal Split": PROJECT_ROOT
    / "AI"
    / "authentication"
    / "eer_experiment_temporal_split_all_unknowns",
    "Random Split": PROJECT_ROOT
    / "AI"
    / "authentication"
    / "eer_experiment_random_split_all_unknowns",
}
EXPECTED_FEATURE_PIPELINE = (
    "sequence_statistics_contact_gate_benchmark_live.extract_dataset_statistics"
)
LOG_PATH = (
    PROJECT_ROOT
    / "all_unknowns_offline_recognizer_logs"
    / "recognition_log.jsonl"
)


@dataclass(frozen=True)
class ScenarioModel:
    model_type: str
    unknown_user: str
    enrolled_users: tuple[str, ...]
    model: RandomForestClassifier
    threshold: float
    eer: float | None
    eer_method: str
    summary: dict[str, Any]
    model_path: Path

    @property
    def display_name(self) -> str:
        return f"{self.model_type} — Unknown: {self.unknown_user}"


def available_model_types() -> tuple[str, ...]:
    return tuple(EXPERIMENTS)


def available_scenarios(model_type: str) -> tuple[str, ...]:
    root = _experiment_root(model_type)
    if not root.is_dir():
        raise RecognitionError(f"Experiment output folder is missing: {root}")
    return tuple(
        sorted(
            scenario_dir.name
            for scenario_dir in root.iterdir()
            if scenario_dir.is_dir()
            and (scenario_dir / "random_forest_model.pkl").is_file()
        )
    )


def _experiment_root(model_type: str) -> Path:
    try:
        return EXPERIMENTS[model_type]
    except KeyError as error:
        raise RecognitionError(f"Unsupported model type: {model_type}") from error


def load_scenario(model_type: str, unknown_user: str) -> ScenarioModel:
    root = _experiment_root(model_type)
    if unknown_user not in available_scenarios(model_type):
        raise RecognitionError(
            f"No saved {model_type} model exists for Unknown scenario '{unknown_user}'."
        )

    scenario_dir = root / unknown_user
    model_path = scenario_dir / "random_forest_model.pkl"
    summary_path = scenario_dir / "experiment_summary.json"
    eer_csv_path = scenario_dir / "eer_summary.csv"
    if not summary_path.is_file() or not eer_csv_path.is_file():
        raise RecognitionError(
            f"Incomplete scenario '{unknown_user}': experiment_summary.json or eer_summary.csv is missing."
        )

    try:
        payload = joblib.load(model_path)
    except Exception as error:
        raise RecognitionError(f"Could not load scenario PKL: {error}") from error
    if not isinstance(payload, dict) or "model" not in payload:
        raise RecognitionError("Scenario PKL is not a valid experiment model payload.")
    model = payload["model"]
    if not isinstance(model, RandomForestClassifier):
        raise RecognitionError(
            f"Scenario PKL contains {type(model).__name__}, not a RandomForestClassifier."
        )

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        with eer_csv_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            eer_rows = list(csv.DictReader(file))
    except (OSError, json.JSONDecodeError, csv.Error) as error:
        raise RecognitionError(f"Could not read scenario metadata: {error}") from error
    if len(eer_rows) != 1:
        raise RecognitionError(
            f"Scenario EER summary must contain exactly one row; found {len(eer_rows)}."
        )
    eer_row = eer_rows[0]

    enrolled_users = tuple(str(user) for user in payload.get("enrolled_users", ()))
    classes = tuple(str(user) for user in model.classes_.tolist())
    metadata_unknown = str(payload.get("unknown_user", ""))
    summary_unknown = str(summary.get("unknown_user", ""))
    if unknown_user != metadata_unknown or unknown_user != summary_unknown:
        raise RecognitionError(
            "Scenario folder, PKL, and experiment summary disagree on the held-out Unknown user."
        )
    if str(eer_row.get("unknown_user", "")) != unknown_user:
        raise RecognitionError("Scenario EER CSV does not match the selected Unknown user.")
    if (
        len(enrolled_users) != 7
        or len(enrolled_users) != len(set(enrolled_users))
        or set(classes) != set(enrolled_users)
    ):
        raise RecognitionError(
            "PKL must contain exactly seven enrolled users matching the fitted Random Forest classes."
        )
    if summary.get("enrolled_users") != list(enrolled_users):
        raise RecognitionError("PKL and JSON summary disagree on enrolled users.")
    if {name for name in eer_row.get("known_users", "").split("|") if name} != set(
        enrolled_users
    ):
        raise RecognitionError("EER CSV and PKL disagree on enrolled users.")
    if unknown_user in enrolled_users:
        raise RecognitionError("The selected held-out user is incorrectly enrolled.")

    for source_name, source_value in (
        ("PKL", payload.get("feature_dimension")),
        ("JSON summary", summary.get("feature_dimension")),
        ("EER CSV", eer_row.get("feature_dimension")),
        ("fitted model", getattr(model, "n_features_in_", None)),
    ):
        try:
            dimension = int(source_value)
        except (TypeError, ValueError) as error:
            raise RecognitionError(f"{source_name} has no valid feature dimension.") from error
        if dimension != FEATURE_COUNT:
            raise RecognitionError(
                f"{source_name} expects {dimension} features; expected {FEATURE_COUNT}."
            )
    if payload.get("feature_pipeline") != EXPECTED_FEATURE_PIPELINE:
        raise RecognitionError("PKL feature pipeline does not match the original RF feature extractor.")
    if summary.get("model_fit_count") != 1:
        raise RecognitionError("Scenario metadata does not record exactly one fitted model.")
    if int(eer_row.get("model_fit_count", 0)) != 1:
        raise RecognitionError("EER summary does not record exactly one fitted model.")

    rf_parameters = payload.get("rf_parameters", {})
    summary_parameters = summary.get("rf_parameters", {})
    for parameter in ("n_estimators", "random_state", "class_weight", "n_jobs"):
        expected = rf_parameters.get(parameter)
        if summary_parameters.get(parameter) != expected:
            raise RecognitionError(
                f"PKL and JSON summary disagree on Random Forest parameter '{parameter}'."
            )
        if getattr(model, parameter, object()) != expected:
            raise RecognitionError(
                f"Fitted model parameter '{parameter}' does not match its saved metadata."
            )

    try:
        json_eer = summary["eer"]
        threshold = float(json_eer["eer_threshold"])
        csv_threshold = float(eer_row["eer_threshold"])
        eer_value = (
            float(json_eer["eer"])
            if json_eer.get("eer") is not None
            else None
        )
        csv_eer = float(eer_row["eer"]) if eer_row.get("eer") else None
        eer_method = str(json_eer["method"])
    except (KeyError, TypeError, ValueError) as error:
        raise RecognitionError(
            f"Scenario does not contain a valid per-model EER threshold: {error}"
        ) from error
    if (
        not math.isfinite(threshold)
        or not 0 <= threshold <= 1
        or not math.isclose(threshold, csv_threshold, rel_tol=0.0, abs_tol=1e-12)
        or (
            (eer_value is None) != (csv_eer is None)
            or (
                eer_value is not None
                and csv_eer is not None
                and not math.isclose(
                    eer_value,
                    csv_eer,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            )
        )
    ):
        raise RecognitionError(
            "Per-scenario JSON and CSV EER values/thresholds are inconsistent."
        )

    return ScenarioModel(
        model_type=model_type,
        unknown_user=unknown_user,
        enrolled_users=enrolled_users,
        model=model,
        threshold=threshold,
        eer=eer_value,
        eer_method=eer_method,
        summary=summary,
        model_path=model_path,
    )


def _read_ground_truth_label(csv_path: Path) -> str | None:
    try:
        frame = pd.read_csv(csv_path, usecols=["label"])
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    labels = frame["label"].dropna().astype(str).str.strip().unique().tolist()
    if len(labels) != 1 or not labels[0]:
        return None
    return labels[0]


def recognize_csv(csv_path: Path, scenario: ScenarioModel) -> dict[str, Any]:
    csv_path = Path(csv_path)
    try:
        raw_data = validate_csv(csv_path)
        features = extract_dataset_statistics(raw_data[np.newaxis, :, :])
        if features.shape != (1, FEATURE_COUNT):
            raise RecognitionError(
                f"Feature extraction returned {features.shape}; expected (1, {FEATURE_COUNT})."
            )
        if not np.isfinite(features).all():
            raise RecognitionError("Feature extraction produced a non-finite value.")

        model_prediction = scenario.model.predict(features)
        class_probabilities = scenario.model.predict_proba(features)[0]
        probabilities = {
            str(class_name): float(probability)
            for class_name, probability in zip(
                scenario.model.classes_.tolist(),
                class_probabilities,
            )
        }
        predicted_identity = str(model_prediction[0])
        confidence = probabilities[predicted_identity]
        prediction = {
            "csv_file": csv_path.name,
            "csv_path": str(csv_path.resolve()),
            "predicted_identity": predicted_identity,
            "confidence": confidence,
            "threshold": scenario.threshold,
            "acceptance": (
                "Accept" if confidence >= scenario.threshold else "Reject"
            ),
            "probabilities": sorted(
                probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            ),
        }
        true_label = _read_ground_truth_label(csv_path)
        if true_label in scenario.enrolled_users:
            label_role = "Registered"
        elif true_label == scenario.unknown_user:
            label_role = "Held-out Unknown"
        elif true_label is None:
            label_role = "Unavailable"
        else:
            label_role = "Outside this scenario"
        return {
            **prediction,
            "true_label": true_label,
            "label_role": label_role,
            "scenario_unknown_user": scenario.unknown_user,
            "model_type": scenario.model_type,
            "status": "OK",
            "error": None,
        }
    except RecognitionError as error:
        return {
            "csv_file": csv_path.name,
            "csv_path": str(csv_path.resolve()),
            "true_label": None,
            "label_role": "Unavailable",
            "scenario_unknown_user": scenario.unknown_user,
            "model_type": scenario.model_type,
            "predicted_identity": None,
            "confidence": None,
            "threshold": scenario.threshold,
            "acceptance": None,
            "probabilities": [],
            "status": "Error",
            "error": str(error),
        }
    except (OSError, ValueError, TypeError) as error:
        return {
            "csv_file": csv_path.name,
            "csv_path": str(csv_path.resolve()),
            "true_label": None,
            "label_role": "Unavailable",
            "scenario_unknown_user": scenario.unknown_user,
            "model_type": scenario.model_type,
            "predicted_identity": None,
            "confidence": None,
            "threshold": scenario.threshold,
            "acceptance": None,
            "probabilities": [],
            "status": "Error",
            "error": f"Could not recognize CSV: {error}",
        }


def recognize_many(
    csv_paths: tuple[Path, ...] | list[Path],
    scenario: ScenarioModel,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results = [recognize_csv(Path(path), scenario) for path in csv_paths]
    processed = [row for row in results if row["status"] == "OK"]
    accepted = [row for row in processed if row["acceptance"] == "Accept"]
    rejected = [row for row in processed if row["acceptance"] == "Reject"]

    registered_labeled = [
        row for row in processed if row["label_role"] == "Registered"
    ]
    unknown_labeled = [
        row for row in processed if row["label_role"] == "Held-out Unknown"
    ]
    correct_registered = [
        row
        for row in registered_labeled
        if row["acceptance"] == "Accept"
        and row["predicted_identity"] == row["true_label"]
    ]
    correctly_rejected_unknown = [
        row for row in unknown_labeled if row["acceptance"] == "Reject"
    ]
    scored = registered_labeled + unknown_labeled
    correct_decisions = correct_registered + correctly_rejected_unknown
    return results, {
        "total": len(results),
        "processed": len(processed),
        "errors": len(results) - len(processed),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "registered_labeled": len(registered_labeled),
        "correct_registered_accepts": len(correct_registered),
        "held_out_unknown_labeled": len(unknown_labeled),
        "correct_unknown_rejections": len(correctly_rejected_unknown),
        "scored_labeled": len(scored),
        "correct_labeled_decisions": len(correct_decisions),
        "labeled_decision_accuracy": (
            len(correct_decisions) / len(scored) if scored else None
        ),
    }


def append_batch_log(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    scenario: ScenarioModel,
    log_path: Path = LOG_PATH,
) -> Path:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    batch = {
        "model_type": scenario.model_type,
        "unknown_user_scenario": scenario.unknown_user,
        "threshold": scenario.threshold,
        "results": results,
        "summary": summary,
    }
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(batch, ensure_ascii=False) + "\n")
    return log_path
