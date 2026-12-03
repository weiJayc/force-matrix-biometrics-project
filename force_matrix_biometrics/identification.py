"""Live open-set identification: name the person who pressed the sensor, or answer "unknown".

PressDetector cuts each press out of the live frame stream as the same onset window the model was
trained on. The CNN's 32-value feature vector (embed) is taken, and its cosine similarity to each enrolled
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
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .cnn import (
    DEFAULT_MAX_VALUE,
    Frame,
    OnsetConfig,
    _require_torch,
    build_dataset_bundle,
    build_model_from_metadata,
    extract_window,
    find_onset,
    frame_totals,
    pre_onset_baseline,
    recording_day,
)


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "cnn2400_onset_time_epoch250_lr2e-4"
CENTROIDS_FILE = "centroids.json"
# Day-split experiments (one stranger left out per fold): at 0.85 about 10% of strangers' single
# presses were accepted, and about 43% of enrolled people's presses were named correctly.
DEFAULT_THRESHOLD = 0.85
# A press counts as released once the signal drops below this share of its peak rise (at least
# onset_threshold). Relative to the press, because the resting level itself moves between presses.
RELEASE_FRACTION = 0.25
# Listen again after this many frames even if the signal never came back down, so that an object
# left on the sensor or a shifted baseline cannot block detection for good.
MAX_HOLD_FRAMES = 300


@dataclass(frozen=True)
class IdentificationResult:
    """outcome "identified" names `name`; "unknown" means no one reached the threshold."""

    outcome: Literal["identified", "unknown"]
    name: str | None
    # (person, cosine similarity), most similar first.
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


class PressDetector:
    """Cuts presses out of a live frame stream, fed one frame at a time.

    Every frame is tested with find_onset, the rule used on the training recordings. When it
    fires, the baseline and pre_onset_frames come from the frames already buffered, and the rest
    of the window from the frames that follow. Because the frames before the press are always
    there, the training pipeline's fallback for presses that began before the recording is not
    needed. After a press it waits for the release, or one long press would be detected repeatedly.
    """

    def __init__(self, config: OnsetConfig) -> None:
        self._config = config
        # Position of the tested frame in the buffer: the fewest earlier frames find_onset needs.
        self._onset = config.earliest_onset
        self.reset()

    def reset(self) -> None:
        """Forget everything buffered. Call after a gap in the stream."""
        self._frames: list[Frame] = []
        self._release_level: float | None = None
        self._held_frames = 0
        # arming: filling the buffer; ready: waiting for a press; collecting; holding: not released
        self.phase: Literal["arming", "ready", "collecting", "holding"] = "arming"

    def feed(self, frame: np.ndarray) -> list[Frame] | None:
        """Add one frame. Returns the model's input window when a press is complete."""
        config = self._config
        raw = frame.tolist()
        if self._release_level is not None:
            self._held_frames += 1
            if frame_totals([raw])[0] > self._release_level and self._held_frames < MAX_HOLD_FRAMES:
                self._frames.clear()
                return None

        self._frames.append(raw)
        if self.phase != "collecting":
            needed = self._onset + 2  # find_onset also looks at the frame after the tested one
            del self._frames[:-needed]
            if len(self._frames) < needed:
                return None
            self._release_level = None
            self.phase = "ready"
            if find_onset(self._frames, config) is None:
                return None
            self.phase = "collecting"

        start = self._onset - config.pre_onset_frames
        if len(self._frames) < start + config.window_frames:
            return None
        baseline = pre_onset_baseline(self._frames, self._onset, config)
        window = extract_window(self._frames, start, baseline, config.window_frames)
        self.reset()
        self.phase = "holding"
        rise = max(config.onset_threshold, RELEASE_FRACTION * max(frame_totals(window)))
        self._release_level = frame_totals([baseline])[0] + rise
        return window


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

        if meta["preprocess"] != "onset":
            raise ValueError("Live identification needs a model trained with --preprocess onset")

        self.labels: tuple[str, ...] = tuple(meta["labels"])
        self.onset_config = OnsetConfig(**meta["onset_config"])
        self._center = np.asarray(enrolled["center"], dtype=np.float64)
        self._centroids = np.asarray(enrolled["centroids"], dtype=np.float64)

    def similarities(self, windows: Sequence) -> np.ndarray:
        """Cosine similarity of each window to each enrolled person: shape (windows, people)."""
        features = _embed(self._torch, self._model, windows)
        return _unit_rows(features - self._center) @ self._centroids.T

    def rank(self, window: list[Frame]) -> tuple[tuple[str, float], ...]:
        """(person, similarity) for one window from PressDetector, most similar first. See decide()."""
        scores = self.similarities([window])[0]
        return tuple((self.labels[i], float(scores[i])) for i in np.argsort(scores)[::-1])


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
        tail_correction=meta.get("tail_correction"),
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

    days = sorted({recording_day(s.path) for s in samples})
    return {
        "labels": list(labels),
        "center": center.tolist(),
        "centroids": centroids.tolist(),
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
    print(f"Days: {', '.join(enrolled['enrollment_days'])}")
