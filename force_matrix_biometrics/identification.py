"""Live open-set identification: name the person who pressed the sensor, or answer "unknown".

A press is turned into the model's input exactly as in training (onset window or resize),
the CNN's 32-value feature vector (embed) is taken, and its cosine similarity to each enrolled
person's centroid is computed. The most similar person is named when the similarity reaches the
threshold; otherwise the press is unknown. This is the "centroid distance" scorer of
evaluate_open_set.py (distance_scores), which rejected strangers better than softmax.

The centroids are computed once from the dataset and saved next to the model:

    python build_centroids.py                     # default model, dataset/
    python build_centroids.py --model-dir models/<name> --dataset-root D:\\path\\to\\dataset
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .cnn import (
    DEFAULT_MAX_VALUE,
    OnsetConfig,
    RecordingSample,
    _require_torch,
    build_dataset_bundle,
    build_model_from_metadata,
    build_onset_sample,
    find_onset,
    recording_day,
    resize_frames,
)


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "cnn2400_onset_time_epoch250_lr3e-4"
CENTROIDS_FILE = "centroids.json"
# Day-split experiments (one stranger left out per fold): at 0.85 about 10% of strangers' single
# presses were accepted, and about 45% of enrolled people's presses were named correctly.
DEFAULT_THRESHOLD = 0.85


@dataclass(frozen=True)
class IdentificationResult:
    """outcome "identified" names `name`; "unknown" means no one reached the threshold;
    "retry" means the press could not be scored (see `detail`)."""

    outcome: Literal["identified", "unknown", "retry"]
    name: str | None
    # (person, cosine similarity), most similar first. Empty for "retry".
    similarities: tuple[tuple[str, float], ...]
    detail: str


def decide(similarities: Sequence[tuple[str, float]], threshold: float) -> IdentificationResult:
    """Name the most similar person if their similarity reaches the threshold."""
    best_name, best_score = similarities[0]
    ranked = tuple(similarities)
    if best_score >= threshold:
        return IdentificationResult("identified", best_name, ranked, f"相似度 {best_score:.3f} ≥ 門檻 {threshold:.2f}")
    return IdentificationResult(
        "unknown", None, ranked, f"最像 {best_name}，相似度 {best_score:.3f} < 門檻 {threshold:.2f}"
    )


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.clip(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12, None)


def _load_model(model_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    torch, _, _, _ = _require_torch()
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    model = build_model_from_metadata(meta)
    model.load_state_dict(torch.load(model_dir / "pressure_cnn.pt", map_location="cpu", weights_only=True))
    model.eval()
    return torch, model, meta


def _embed(torch: Any, model: Any, windows: Sequence[Sequence[Sequence[Sequence[float]]]]) -> np.ndarray:
    tensor = torch.tensor(windows, dtype=torch.float32).unsqueeze(1) / DEFAULT_MAX_VALUE
    with torch.inference_mode():
        return model.embed(tensor).numpy()


class CNNIdentifier:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        centroids_path = model_dir / CENTROIDS_FILE
        if not centroids_path.exists():
            raise FileNotFoundError(f"找不到 {centroids_path}，請先執行 python build_centroids.py")

        self._torch, self._model, meta = _load_model(model_dir)
        enrolled = json.loads(centroids_path.read_text(encoding="utf-8"))
        if tuple(enrolled["labels"]) != tuple(meta["labels"]):
            raise ValueError(f"{CENTROIDS_FILE} does not match the model's labels; rerun build_centroids.py")

        self.labels: tuple[str, ...] = tuple(meta["labels"])
        self.recording_frames = int(enrolled["recording_frames"])
        self.grid_shape = (int(meta["rows"]), int(meta["cols"]))
        self._preprocess = meta["preprocess"]
        self._target_frames = int(meta["target_frames"])
        self._onset_config = OnsetConfig(**meta["onset_config"]) if self._preprocess == "onset" else None
        self._tail_correction = meta.get("tail_correction")
        self._center = np.asarray(enrolled["center"], dtype=np.float64)
        self._centroids = np.asarray(enrolled["centroids"], dtype=np.float64)

    def model_input(self, frames: Sequence[np.ndarray]) -> list | str:
        """The model's input window for one press, or a message saying why it cannot be scored."""
        data = np.asarray(frames, dtype=np.float64)
        if data.ndim != 3 or data.shape[1:] != self.grid_shape:
            return "感測矩陣的尺寸與模型設定不符。"
        if not np.isfinite(data).all():
            return "感測值無效。"
        raw = data.tolist()
        if self._onset_config is None:
            return resize_frames(raw, self._target_frames)

        onset = find_onset(raw, self._onset_config)
        if onset is None:
            return "未偵測到按壓，請在收集期間按壓感測器。"
        sample = RecordingSample(path=Path("live"), label="", frames=raw, raw_frames=raw, onset=onset)
        return build_onset_sample(sample, self._tail_correction, self._onset_config).frames

    def similarities(self, windows: Sequence) -> np.ndarray:
        """Cosine similarity of each window to each enrolled person: shape (windows, people)."""
        features = _embed(self._torch, self._model, windows)
        return _unit_rows(features - self._center) @ self._centroids.T

    def identify(self, frames: Sequence[np.ndarray], threshold: float = DEFAULT_THRESHOLD) -> IdentificationResult:
        window = self.model_input(frames)
        if isinstance(window, str):
            return IdentificationResult("retry", None, (), window)
        scores = self.similarities([window])[0]
        order = np.argsort(scores)[::-1]
        return decide(tuple((self.labels[i], float(scores[i])) for i in order), threshold)


def build_centroids(model_dir: Path = DEFAULT_MODEL_DIR, dataset_root: Path = Path("dataset")) -> dict[str, Any]:
    """Every recording of each enrolled person becomes enrollment data, including the ones the
    model was validated on: the latest presses are the closest to how people press now."""
    torch, model, meta = _load_model(model_dir)
    labels = tuple(meta["labels"])
    onset_config = OnsetConfig(**meta["onset_config"]) if meta["preprocess"] == "onset" else None
    bundle = build_dataset_bundle(
        dataset_root=dataset_root,
        labels=labels,
        target_frames=meta["target_frames"],
        validation_ratio=0.0,
        split_strategy="random",
        seed=0,
        preprocess=meta["preprocess"],
        onset_config=onset_config,
        tail_correction=meta.get("tail_correction"),  # the model's own, as at live time
    )
    samples = bundle.train_samples
    features = np.concatenate([
        _embed(torch, model, [s.frames for s in samples[start : start + 256]])
        for start in range(0, len(samples), 256)
    ])
    y = np.array([bundle.label_to_index[s.label] for s in samples])

    # Same steps as evaluate_open_set.distance_scores.
    center = features.mean(axis=0)
    unit = _unit_rows(features - center)
    centroids = _unit_rows(np.stack([unit[y == c].mean(axis=0) for c in range(len(labels))]))

    lengths = Counter(len(s.raw_frames or s.frames) for s in samples)
    days = sorted({recording_day(s.path) for s in samples})
    return {
        "labels": list(labels),
        "center": center.tolist(),
        "centroids": centroids.tolist(),
        "recording_frames": lengths.most_common(1)[0][0],
        "enrollment_counts": {label: int((y == i).sum()) for i, label in enumerate(labels)},
        "enrollment_days": days,
        "dataset_root": str(dataset_root),
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute each enrolled person's centroid for live identification.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    args = parser.parse_args(argv)

    enrolled = build_centroids(args.model_dir, args.dataset_root)
    path = args.model_dir / CENTROIDS_FILE
    path.write_text(json.dumps(enrolled, indent=2), encoding="utf-8")
    counts = ", ".join(f"{k} {v}" for k, v in enrolled["enrollment_counts"].items())
    print(f"Wrote {path}")
    print(f"Enrollment presses: {counts}")
    print(f"Days: {', '.join(enrolled['enrollment_days'])}; recordings are {enrolled['recording_frames']} frames")
