from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AI_ROOT = PROJECT_ROOT / "AI"
AUTH_ROOT = AI_ROOT / "authentication"
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))
if str(AUTH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTH_ROOT))

from data_loader import load_csv
from sequence_statistics_contact_gate_benchmark_live import (
    NO_CONTACT_USER,
    REGISTRATION_RATIO,
    USERS,
    extract_dataset_statistics,
)
from AI.authentication import random_forest_temporal_split_all_unknowns_eer_experiment as temporal_protocol
from AI.authentication.average_eer_offline_rf_recognizer.recognizer import (
    FEATURE_COUNT,
    FEATURE_PIPELINE,
    EXPECTED_USERS,
    MODEL_ROOT,
    RecognitionError,
    load_average_eer_result,
)
from AI.authentication.random_forest_fixed_dataset_all_unknowns_eer_experiment import (
    RANDOM_SEED,
    RF_CLASS_WEIGHT,
    RF_N_ESTIMATORS,
    RF_N_JOBS,
)

DATA_DIR = PROJECT_ROOT / "dataset"
EXCLUDED_PATH_PARTS = {"legacy", "legency"}
RANDOM_TEST_RATIO = 1.0 - REGISTRATION_RATIO


def _load_records() -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    excluded_timestamp_count = 0
    for path in sorted(DATA_DIR.rglob("*.csv")):
        if any(part.lower() in EXCLUDED_PATH_PARTS for part in path.parts):
            continue
        data, csv_label = load_csv(path)
        label = str(csv_label).strip()
        if data.shape != (50, 16):
            raise ValueError(f"{path} has shape {data.shape}; expected (50, 16).")
        if not np.isfinite(data).all():
            raise ValueError(f"{path} contains non-finite sensor values.")
        if path.parent.name != label:
            raise ValueError(
                f"Folder label '{path.parent.name}' disagrees with CSV label '{label}': {path}"
            )
        if label not in set(EXPECTED_USERS) | {NO_CONTACT_USER}:
            raise ValueError(f"Unexpected dataset label '{label}' in {path}.")
        if label == NO_CONTACT_USER:
            continue

        timestamp = ""
        if path.name.lower().endswith(".csv"):
            parsed, _ = temporal_protocol.parse_recording_time(path.name)
            if parsed is not None:
                timestamp = parsed.isoformat(sep=" ")
        if not timestamp:
            excluded_timestamp_count += 1
        records.append(
            {
                "csv_path": path,
                "csv_relative_path": path.relative_to(DATA_DIR).as_posix(),
                "normalized_label": label,
                "recording_timestamp": timestamp,
                "data": np.asarray(data, dtype=np.float32),
            }
        )

    if not records:
        raise ValueError(f"No registered-user CSV samples found under {DATA_DIR}.")
    missing_users = set(EXPECTED_USERS) - {
        record["normalized_label"] for record in records
    }
    if missing_users:
        raise ValueError(f"No samples found for registered user(s): {sorted(missing_users)}")
    return records, excluded_timestamp_count


def _split_records(
    model_type: str, records: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, int]]]:
    training: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}

    for user in EXPECTED_USERS:
        user_records = [
            record for record in records if record["normalized_label"] == user
        ]
        if model_type == "Temporal Split":
            timestamped = [
                record for record in user_records if record["recording_timestamp"]
            ]
            user_train, user_validation = temporal_protocol.assign_temporal_split(
                timestamped
            )
        elif model_type == "Random Split":
            total_count = len(user_records)
            training_count = int(total_count * REGISTRATION_RATIO)
            test_count = total_count - training_count
            if training_count < 1 or test_count < 1:
                raise ValueError(
                    f"{user} requires at least one train and validation sample."
                )
            train_indices, validation_indices = train_test_split(
                np.arange(total_count),
                test_size=test_count,
                random_state=RANDOM_SEED,
                shuffle=True,
            )
            user_train = [user_records[int(index)] for index in train_indices]
            user_validation = [
                user_records[int(index)] for index in validation_indices
            ]
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        if not user_train or not user_validation:
            raise ValueError(f"{user} produced an empty split for {model_type}.")
        training.extend(user_train)
        validation.extend(user_validation)
        split_counts[user] = {
            "total": len(user_train) + len(user_validation),
            "training": len(user_train),
            "validation": len(user_validation),
        }

    training_ids = {record["csv_relative_path"] for record in training}
    validation_ids = {record["csv_relative_path"] for record in validation}
    if training_ids & validation_ids:
        raise AssertionError("Training and validation samples overlap.")
    return training, validation, split_counts


def _save_model(
    model_type: str,
    records: list[dict[str, Any]],
    excluded_timestamp_count: int,
    overwrite: bool,
) -> dict[str, Any]:
    directory = MODEL_ROOT / (
        "temporal_split" if model_type == "Temporal Split" else "random_split"
    )
    model_path = directory / "random_forest_model.pkl"
    metadata_path = directory / "metadata.json"
    if not overwrite and (model_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing {model_type} model files in {directory}; "
            "rerun with --force to replace them."
        )

    training_records, validation_records, split_counts = _split_records(
        model_type, records
    )
    X_train_raw = np.stack([record["data"] for record in training_records])
    y_train = np.asarray(
        [record["normalized_label"] for record in training_records], dtype=str
    )
    X_validation_raw = np.stack([record["data"] for record in validation_records])
    y_validation = np.asarray(
        [record["normalized_label"] for record in validation_records], dtype=str
    )

    X_train = extract_dataset_statistics(X_train_raw)
    X_validation = extract_dataset_statistics(X_validation_raw)
    if X_train.shape != (len(training_records), FEATURE_COUNT):
        raise ValueError(f"Training features have invalid shape {X_train.shape}.")
    if X_validation.shape != (len(validation_records), FEATURE_COUNT):
        raise ValueError(f"Validation features have invalid shape {X_validation.shape}.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_validation).all():
        raise ValueError("Feature extraction produced non-finite values.")

    eer_result = load_average_eer_result(model_type)
    model = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        random_state=RANDOM_SEED,
        class_weight=RF_CLASS_WEIGHT,
        n_jobs=RF_N_JOBS,
    )
    model.fit(X_train, y_train)
    classes = [str(label) for label in model.classes_]
    if set(classes) != set(EXPECTED_USERS) or len(classes) != 8:
        raise AssertionError(f"Expected all eight registered classes; got {classes}.")

    validation_predictions = model.predict(X_validation)
    validation_accuracy = float(np.mean(validation_predictions == y_validation))
    metadata: dict[str, Any] = {
        "model_type": model_type,
        "split_type": model_type,
        "classes": classes,
        "users": list(EXPECTED_USERS),
        "label_mapping": {label: index for index, label in enumerate(classes)},
        "feature_dimension": FEATURE_COUNT,
        "feature_pipeline": FEATURE_PIPELINE,
        "feature_configuration": {
            "input_shape_per_csv": [50, 16],
            "output_dimension": FEATURE_COUNT,
            "feature_order": "The existing extractor's fixed return order.",
        },
        "preprocessing_configuration": {
            "normalization": "none",
            "input_dtype": "float32",
        },
        "random_forest_parameters": {
            "n_estimators": RF_N_ESTIMATORS,
            "random_state": RANDOM_SEED,
            "class_weight": RF_CLASS_WEIGHT,
            "n_jobs": RF_N_JOBS,
        },
        "average_eer": eer_result["average_eer"],
        "threshold": eer_result["threshold"],
        "eer_method": eer_result["method"],
        "far_at_average_eer": eer_result["far_at_eer"],
        "frr_at_average_eer": eer_result["frr_at_eer"],
        "threshold_source": eer_result["source"],
        "threshold_curve_source": eer_result["curve_source"],
        "score_definition": eer_result["score_definition"],
        "acceptance_rule": eer_result["acceptance_rule"],
        "threshold_calibration_note": (
            "The saved operating point comes from averaged FAR/FRR curves of "
            "seven-class All Unknowns scenario models; its score semantics match "
            "maximum class probability, but calibration on this eight-class model "
            "has not been independently measured."
        ),
        "training_sample_count": len(training_records),
        "validation_sample_count": len(validation_records),
        "split_counts_by_user": split_counts,
        "excluded_unparseable_timestamp_count": (
            excluded_timestamp_count if model_type == "Temporal Split" else 0
        ),
        "validation_accuracy": validation_accuracy,
        "fit_count": 1,
    }
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, model_path)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "model_type": model_type,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "classes": classes,
        "features": int(model.n_features_in_),
        "training_samples": len(training_records),
        "validation_samples": len(validation_records),
        "validation_accuracy": validation_accuracy,
        "average_eer": eer_result["average_eer"],
        "threshold": eer_result["threshold"],
    }


def build_models(overwrite: bool = False) -> list[dict[str, Any]]:
    records, excluded_timestamp_count = _load_records()
    return [
        _save_model(
            model_type,
            records,
            excluded_timestamp_count,
            overwrite=overwrite,
        )
        for model_type in ("Temporal Split", "Random Split")
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the separate Temporal and Random 8-class RF models."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace only this tool's own saved 8-class model artifacts.",
    )
    arguments = parser.parse_args()
    try:
        results = build_models(overwrite=arguments.force)
    except (OSError, ValueError, RecognitionError) as error:
        parser.error(str(error))
    for result in results:
        print(
            f"{result['model_type']}: classes={len(result['classes'])}, "
            f"features={result['features']}, train={result['training_samples']}, "
            f"validation={result['validation_samples']}, "
            f"validation_accuracy={result['validation_accuracy']:.6f}, "
            f"average_eer={result['average_eer']:.8f}, "
            f"threshold={result['threshold']:.8f}"
        )
        print(f"  PKL: {result['model_path']}")
        print(f"  metadata: {result['metadata_path']}")


if __name__ == "__main__":
    main()
