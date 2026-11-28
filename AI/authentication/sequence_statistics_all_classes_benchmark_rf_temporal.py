from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

import sequence_statistics_all_classes_benchmark_rf as benchmark
from data_loader import load_csv

DATA_DIR = benchmark.DATA_DIR
OUTPUT_DIR = Path(__file__).resolve().parent / (
    "sequence_statistics_all_classes_rf_temporal_results"
)
TIMESTAMP_PATTERN = re.compile(r"^(?P<timestamp>\d{8}_\d{6})_.+\.csv$")
TEMPORAL_SPLIT_PATH = OUTPUT_DIR / (
    "sequence_statistics_all_classes_rf_temporal_split_summary.csv"
)


def parse_recording_time(filename: str) -> datetime | None:
    match = TIMESTAMP_PATTERN.fullmatch(filename)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group("timestamp"), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def load_temporal_data() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    files = sorted(DATA_DIR.rglob("*.csv"))
    legacy_files = [
        path
        for path in files
        if any(part.lower() in {"legacy", "legency"} for part in path.parts)
    ]
    if legacy_files:
        raise ValueError(
            "Refusing to run because legacy CSV files were found: "
            + ", ".join(str(path) for path in legacy_files)
        )

    matrices: list[np.ndarray] = []
    labels: list[str] = []
    records: list[dict] = []
    excluded_background = 0
    excluded_unparseable: list[str] = []
    excluded_invalid_shape: list[str] = []

    for path in files:
        if path.parent.name.casefold() == benchmark.NO_CONTACT_USER.casefold():
            excluded_background += 1
            continue

        recording_time = parse_recording_time(path.name)
        if recording_time is None:
            excluded_unparseable.append(str(path))
            continue

        data, csv_label = load_csv(path)
        if data.shape != (50, 16):
            excluded_invalid_shape.append(str(path))
            continue
        if path.parent.name != csv_label:
            raise ValueError(
                f"Folder/label mismatch: folder={path.parent.name}, "
                f"CSV label={csv_label}, path={path}"
            )
        if csv_label not in benchmark.ALL_CLASSES:
            raise ValueError(f"Unexpected user label {csv_label!r} in {path}")

        matrices.append(data)
        labels.append(csv_label)
        records.append(
            {
                "source_path": str(path),
                "recording_time": recording_time,
                "user": csv_label,
                "source_index": len(records),
            }
        )

    if excluded_unparseable:
        print(
            f"Excluded files with unparseable recording time: "
            f"{len(excluded_unparseable)}"
        )
        for path in excluded_unparseable:
            print(f"  {path}")
    if excluded_invalid_shape:
        print(f"Excluded invalid-shape CSV files: {len(excluded_invalid_shape)}")
        for path in excluded_invalid_shape:
            print(f"  {path}")
    print(f"Excluded background samples: {excluded_background}")

    if not matrices:
        raise ValueError("No valid timestamped enrolled-user samples were found")
    X = np.asarray(matrices, dtype=np.float32)
    y = np.asarray(labels)
    if set(y.tolist()) != set(benchmark.ALL_CLASSES):
        raise ValueError(
            f"Expected all enrolled classes {benchmark.ALL_CLASSES}, "
            f"found {tuple(sorted(set(y.tolist())))}"
        )
    return X, y, records


def temporal_split_for_user(
    indices: np.ndarray,
    records: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    ordered = sorted(
        (int(index) for index in indices),
        key=lambda index: (
            records[index]["recording_time"],
            records[index]["source_path"],
        ),
    )
    timestamp_groups: list[list[int]] = []
    for index in ordered:
        timestamp = records[index]["recording_time"]
        if (
            not timestamp_groups
            or records[timestamp_groups[-1][0]]["recording_time"] != timestamp
        ):
            timestamp_groups.append([index])
        else:
            timestamp_groups[-1].append(index)

    if len(timestamp_groups) < 2:
        raise ValueError("Temporal split requires at least two timestamp groups")

    target_training_count = int(
        len(ordered) * benchmark.REGISTRATION_RATIO
    )
    boundaries = [
        (sum(len(group) for group in timestamp_groups[:position]), position)
        for position in range(1, len(timestamp_groups))
    ]
    training_count, boundary = min(
        boundaries,
        key=lambda item: (
            abs(item[0] - target_training_count),
            item[0] > target_training_count,
        ),
    )
    training = np.asarray(
        [
            index
            for group in timestamp_groups[:boundary]
            for index in group
        ],
        dtype=np.int64,
    )
    validation = np.asarray(
        [
            index
            for group in timestamp_groups[boundary:]
            for index in group
        ],
        dtype=np.int64,
    )
    if (
        len(training) != training_count
        or len(training) + len(validation) != len(indices)
        or not len(training)
        or not len(validation)
    ):
        raise AssertionError("Temporal split lost samples or created an empty split")
    if max(records[index]["recording_time"] for index in training) > min(
        records[index]["recording_time"] for index in validation
    ):
        raise AssertionError("Training data is not earlier than validation data")
    if {
        records[index]["recording_time"] for index in training
    } & {
        records[index]["recording_time"] for index in validation
    }:
        raise AssertionError("A timestamp group was split between datasets")
    return training, validation


def build_temporal_splits(
    labels: np.ndarray,
    records: list[dict],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict]]:
    training_by_class: dict[str, np.ndarray] = {}
    validation_by_class: dict[str, np.ndarray] = {}
    summary: list[dict] = []

    for class_name in benchmark.ALL_CLASSES:
        indices = np.flatnonzero(labels == class_name)
        training, validation = temporal_split_for_user(indices, records)
        training_by_class[class_name] = training
        validation_by_class[class_name] = validation
        summary.append(
            {
                "class_name": class_name,
                "total_samples": len(indices),
                "training_samples": len(training),
                "validation_samples": len(validation),
                "training_earliest": min(
                    records[index]["recording_time"] for index in training
                ).isoformat(sep=" "),
                "training_latest": max(
                    records[index]["recording_time"] for index in training
                ).isoformat(sep=" "),
                "validation_earliest": min(
                    records[index]["recording_time"] for index in validation
                ).isoformat(sep=" "),
                "validation_latest": max(
                    records[index]["recording_time"] for index in validation
                ).isoformat(sep=" "),
                "training_ratio": len(training) / len(indices),
                "target_training_ratio": benchmark.REGISTRATION_RATIO,
            }
        )

    return training_by_class, validation_by_class, summary


def run_temporal_benchmark() -> dict:
    X, labels, records = load_temporal_data()
    benchmark.print_dataset_information(X, labels)
    print("\nExtracting Sequence Statistics...")
    X_features = benchmark.extract_dataset_statistics(X)
    print(f"Sequence feature shape : {X_features.shape}")
    if X_features.shape[1] != 67:
        raise ValueError(
            f"Expected 67 Sequence Statistics features, got "
            f"{X_features.shape[1]}"
        )
    if np.isnan(X_features).any():
        raise ValueError("NaN detected in Sequence Statistics features")

    registration, test, split_summary = build_temporal_splits(labels, records)
    training_indices = np.concatenate(
        [registration[class_name] for class_name in benchmark.ALL_CLASSES]
    )
    validation_indices = np.concatenate(
        [test[class_name] for class_name in benchmark.ALL_CLASSES]
    )
    if np.intersect1d(training_indices, validation_indices).size:
        raise AssertionError("Training and validation samples overlap")
    if len(training_indices) + len(validation_indices) != len(records):
        raise AssertionError("Temporal split does not cover all included samples")

    for row in split_summary:
        print(
            f"\nClass: {row['class_name']}\n"
            f"Samples: {row['total_samples']}\n"
            f"Training: {row['training_samples']} "
            f"({row['training_earliest']} to {row['training_latest']})\n"
            f"Validation: {row['validation_samples']} "
            f"({row['validation_earliest']} to {row['validation_latest']})"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    benchmark.OUTPUT_DIR = OUTPUT_DIR
    benchmark.RF_RESULTS_PATH = OUTPUT_DIR / (
        "sequence_statistics_all_classes_benchmark_rf_live.jsonl"
    )
    benchmark.PER_SAMPLE_RESULTS_PATH = OUTPUT_DIR / (
        "sequence_statistics_all_classes_rf_per_sample.csv"
    )
    benchmark.COMPARISON_REPORT_PATH = OUTPUT_DIR / (
        "sequence_statistics_all_classes_rf_benchmark_summary.txt"
    )

    result, samples = benchmark.evaluate_random_forest(
        X_features,
        labels,
        repeat=1,
        registration_by_class=registration,
        test_by_class=test,
    )
    benchmark.RF_RESULTS_PATH.write_text(
        json.dumps(result, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = benchmark.save_artifacts(
        [result],
        samples,
        experiment_label="Temporal Random Forest",
    )

    with TEMPORAL_SPLIT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(split_summary[0]))
        writer.writeheader()
        writer.writerows(split_summary)

    original = benchmark._original_summary()
    with benchmark.COMPARISON_REPORT_PATH.open("w", encoding="utf-8") as file:
        file.write("Temporal Random Forest benchmark comparison\n")
        file.write(
            "The original live benchmark may include background and uses "
            "random splits; it is not directly comparable to this "
            "background-excluded temporal experiment.\n"
        )
        file.write(
            f"Temporal RF summary: "
            f"{json.dumps(summary, ensure_ascii=False, default=str)}\n"
        )
        file.write(
            f"Original summary: "
            f"{json.dumps(original, ensure_ascii=False, default=str)}\n"
        )

    print("\nTemporal Random Forest summary:")
    print(f"  train samples={result['train_samples']}")
    print(f"  validation samples={result['test_samples']}")
    print(f"  accuracy={result['overall_accuracy']:.6f}")
    print(f"  results={OUTPUT_DIR}")
    return summary


def main() -> None:
    print("=" * 110)
    print("SEQUENCE STATISTICS ALL-CLASSES TEMPORAL RANDOM FOREST BENCHMARK")
    print("=" * 110)
    print(
        f"RF parameters: n_estimators={benchmark.RF_N_ESTIMATORS}, "
        f"random_state={benchmark.RANDOM_SEED}, "
        f"class_weight={benchmark.RF_CLASS_WEIGHT}, "
        f"n_jobs={benchmark.RF_N_JOBS}"
    )
    print(f"Classes: {benchmark.ALL_CLASSES}")
    print(
        f"Training ratio: {benchmark.REGISTRATION_RATIO:.0%}; "
        "earliest timestamp group for training, latest for validation; "
        "repeat: 1"
    )
    run_temporal_benchmark()


if __name__ == "__main__":
    main()
