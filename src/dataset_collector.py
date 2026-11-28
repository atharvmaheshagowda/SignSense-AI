"""Dataset collection and CSV persistence for normalized ASL hand landmarks."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.hand_detector import DetectedHand, HandDetector
from src.landmark_features import (
    ASL_STATIC_CLASSES,
    LandmarkFeatureError,
    NUM_FEATURES,
    extract_landmark_features,
)

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "landmarks.csv"
)
TARGET_SAMPLES_PER_CLASS = 250
CSV_HEADER: List[str] = ["label"] + [f"f{i}" for i in range(NUM_FEATURES)]


class DatasetCollectorError(RuntimeError):
    """Raised when dataset loading, validation, or saving fails."""


class DatasetCollector:
    """Collects, validates, and appends labeled 63-feature hand landmark samples."""

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_DATASET_PATH,
        detector: Optional[HandDetector] = None,
        valid_classes: Sequence[str] = ASL_STATIC_CLASSES,
        target_per_class: int = TARGET_SAMPLES_PER_CLASS,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.detector = detector
        self.valid_classes: Tuple[str, ...] = tuple(c.upper() for c in valid_classes)
        self.target_per_class = int(target_per_class)
        self.counts: Dict[str, int] = {label: 0 for label in self.valid_classes}

        if self.csv_path.exists():
            self.load_existing()

    @property
    def total_samples(self) -> int:
        """Total number of valid samples recorded across all classes."""
        return sum(self.counts.values())

    @property
    def target_total_samples(self) -> int:
        """Target total sample count across all configured classes."""
        return len(self.valid_classes) * self.target_per_class

    def is_valid_class(self, label: str) -> bool:
        """Return True if ``label`` is one of the supported static ASL classes."""
        return isinstance(label, str) and label.strip().upper() in self.valid_classes

    def get_count(self, label: str) -> int:
        """Return the number of collected samples for ``label``."""
        return self.counts.get(label.strip().upper(), 0)

    def is_class_complete(self, label: str) -> bool:
        """Return True when ``label`` has reached ``target_per_class`` samples."""
        return self.get_count(label) >= self.target_per_class

    def load_existing(self) -> Dict[str, int]:
        """Load sample counts from an existing CSV file without modifying it."""
        self.counts = {label: 0 for label in self.valid_classes}
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return dict(self.counts)

        try:
            with self.csv_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                if header is None:
                    return dict(self.counts)
                if header != CSV_HEADER:
                    raise DatasetCollectorError(
                        f"Invalid CSV header in '{self.csv_path}'. "
                        f"Expected {len(CSV_HEADER)} columns (label,f0..f62), got {len(header)}."
                    )

                for row in reader:
                    if not row or len(row) != len(CSV_HEADER):
                        continue
                    label = row[0].strip().upper()
                    if label in self.counts:
                        self.counts[label] += 1
        except DatasetCollectorError:
            raise
        except OSError as exc:
            raise DatasetCollectorError(
                f"Failed to read existing dataset '{self.csv_path}': {exc}"
            ) from exc

        return dict(self.counts)

    def validate_sample(
        self, label: str, features: Sequence[float] | np.ndarray
    ) -> Tuple[str, List[float]]:
        """Validate class label and 63 finite numeric features."""
        if not isinstance(label, str):
            raise DatasetCollectorError("Label must be a string.")
        normalized_label = label.strip().upper()
        if normalized_label not in self.valid_classes:
            raise DatasetCollectorError(
                f"Unsupported class '{label}'. Allowed classes: {', '.join(self.valid_classes)}."
            )

        if features is None or len(features) != NUM_FEATURES:
            actual = 0 if features is None else len(features)
            raise DatasetCollectorError(
                f"Expected {NUM_FEATURES} features, got {actual}."
            )

        clean_features: List[float] = []
        for idx, value in enumerate(features):
            try:
                num = float(value)
            except (TypeError, ValueError) as exc:
                raise DatasetCollectorError(
                    f"Feature f{idx} is not numeric: {value!r}."
                ) from exc
            if not math.isfinite(num):
                raise DatasetCollectorError(
                    f"Feature f{idx} is not finite: {num!r}."
                )
            clean_features.append(num)

        return normalized_label, clean_features

    def append_sample(
        self, label: str, features: Sequence[float] | np.ndarray
    ) -> int:
        """Validate and append one labeled sample to the CSV file."""
        clean_label, clean_features = self.validate_sample(label, features)

        try:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = (
                not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            )
            with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if needs_header:
                    writer.writerow(CSV_HEADER)
                writer.writerow([clean_label] + [f"{v:.8f}" for v in clean_features])
        except OSError as exc:
            raise DatasetCollectorError(
                f"Failed to write sample to '{self.csv_path}': {exc}"
            ) from exc

        self.counts[clean_label] += 1
        return self.counts[clean_label]

    def collect_from_frame(
        self,
        frame_bgr: np.ndarray,
        label: str,
        timestamp_ms: Optional[int] = None,
    ) -> Tuple[bool, List[DetectedHand], Optional[str]]:
        """Detect hands in ``frame_bgr`` and save one normalized sample if valid.

        Returns:
            ``(saved, detected_hands, error_message)``
        """
        if self.detector is None:
            raise DatasetCollectorError(
                "DatasetCollector requires a HandDetector to collect from frames."
            )
        if not self.is_valid_class(label):
            return False, [], f"Unsupported class '{label}'."

        hands = self.detector.detect(frame_bgr, timestamp_ms=timestamp_ms)
        if not hands:
            return False, [], "No hand detected"

        try:
            features = extract_landmark_features(hands[0].landmarks)
        except LandmarkFeatureError as exc:
            return False, hands, str(exc)

        self.append_sample(label, features)
        return True, hands, None
