"""Offline sign classification, confidence scoring, smoothing, duplicate guard, and text buffer."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Deque, List, Optional, Sequence

import joblib
import numpy as np

from src.landmark_features import (
    ASL_STATIC_CLASSES,
    LandmarkFeatureError,
    NUM_FEATURES,
    extract_landmark_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sign_classifier.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60

IGNORED_SIGNS = frozenset(
    {"NO_SIGN", "NONE", "Uncertain", "Not Trained", "Collecting..."}
)


class SignRecognizerError(RuntimeError):
    """Raised when model loading, metadata validation, or inference fails."""


@dataclass(frozen=True)
class PredictionResult:
    """Result of classifying a static 63-feature vector or dynamic sequence."""

    label: str
    raw_label: str
    score: Optional[float]
    score_type: str  # "probability", "decision_score", or "none"
    is_confident: bool


class SignRecognizer:
    """Loads a trained local classifier and predicts static ASL signs."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise SignRecognizerError(
                f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold}."
            )

        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.confidence_threshold = float(confidence_threshold)

        self.metadata = self._load_and_validate_metadata(self.metadata_path)
        self.supported_labels: tuple[str, ...] = tuple(self.metadata["supported_labels"])
        self.feature_count: int = int(self.metadata["feature_count"])
        self.model_type: str = str(self.metadata["selected_model_type"])
        self._model = self._load_and_validate_model(self.model_path, self.supported_labels)

    @staticmethod
    def _load_and_validate_metadata(metadata_path: Path) -> dict[str, Any]:
        if not metadata_path.is_file():
            raise SignRecognizerError(
                f"Model metadata file not found at '{metadata_path}'."
            )
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SignRecognizerError(
                f"Failed to read model metadata '{metadata_path}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise SignRecognizerError("Model metadata must be a JSON object.")

        labels = data.get("supported_labels")
        if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
            raise SignRecognizerError("Metadata 'supported_labels' must be a non-empty list of strings.")

        unsupported = [lbl for lbl in labels if lbl not in ASL_STATIC_CLASSES]
        if unsupported:
            raise SignRecognizerError(
                f"Metadata contains unsupported labels: {', '.join(unsupported)}."
            )

        feature_count = data.get("feature_count")
        if feature_count != NUM_FEATURES:
            raise SignRecognizerError(
                f"Metadata 'feature_count' must be {NUM_FEATURES}, got {feature_count}."
            )

        if not data.get("selected_model_type"):
            raise SignRecognizerError("Metadata is missing 'selected_model_type'.")

        return data

    @staticmethod
    def _load_and_validate_model(
        model_path: Path, supported_labels: Sequence[str]
    ) -> Any:
        if not model_path.is_file():
            raise SignRecognizerError(f"Trained model file not found at '{model_path}'.")
        try:
            model = joblib.load(model_path)
        except Exception as exc:
            raise SignRecognizerError(
                f"Failed to load trained model '{model_path}': {exc}"
            ) from exc

        if not hasattr(model, "predict"):
            raise SignRecognizerError("Loaded model does not implement 'predict()'.")

        if hasattr(model, "classes_"):
            model_classes = [str(c) for c in model.classes_]
            unknown = [c for c in model_classes if c not in supported_labels]
            if unknown:
                raise SignRecognizerError(
                    f"Model classes {unknown} are not in metadata supported_labels."
                )

        return model

    def _class_label_at(self, index: int) -> str:
        if hasattr(self._model, "classes_"):
            return str(self._model.classes_[index])
        return str(self.supported_labels[index])

    def predict_features(self, features: Sequence[float] | np.ndarray) -> PredictionResult:
        """Predict an ASL sign label from a 63-feature vector."""
        if features is None or len(features) != self.feature_count:
            actual = 0 if features is None else len(features)
            raise SignRecognizerError(
                f"Expected {self.feature_count} features, got {actual}."
            )

        try:
            arr = np.asarray(features, dtype=np.float64).reshape(1, self.feature_count)
        except (TypeError, ValueError) as exc:
            raise SignRecognizerError(f"Invalid feature vector: {exc}") from exc

        if not np.all(np.isfinite(arr)):
            raise SignRecognizerError("Feature vector contains non-finite values.")

        try:
            if hasattr(self._model, "predict_proba"):
                probs = np.asarray(self._model.predict_proba(arr)[0], dtype=np.float64)
                best_idx = int(np.argmax(probs))
                best_prob = float(probs[best_idx])
                raw_label = self._class_label_at(best_idx)
                self._validate_predicted_label(raw_label)
                confident = best_prob >= self.confidence_threshold
                return PredictionResult(
                    label=raw_label if confident else "Uncertain",
                    raw_label=raw_label,
                    score=best_prob,
                    score_type="probability",
                    is_confident=confident,
                )

            if hasattr(self._model, "decision_function"):
                raw_scores = np.asarray(self._model.decision_function(arr), dtype=np.float64)
                scores = raw_scores.ravel()
                if scores.size == 1 and len(self.supported_labels) == 2:
                    best_idx = 1 if scores[0] >= 0 else 0
                    best_score = float(abs(scores[0]))
                else:
                    best_idx = int(np.argmax(scores))
                    best_score = float(scores[best_idx])
                raw_label = self._class_label_at(best_idx)
                self._validate_predicted_label(raw_label)
                return PredictionResult(
                    label=raw_label,
                    raw_label=raw_label,
                    score=best_score,
                    score_type="decision_score",
                    is_confident=True,
                )

            raw_label = str(self._model.predict(arr)[0])
            self._validate_predicted_label(raw_label)
            return PredictionResult(
                label=raw_label,
                raw_label=raw_label,
                score=None,
                score_type="none",
                is_confident=True,
            )
        except SignRecognizerError:
            raise
        except Exception as exc:
            raise SignRecognizerError(f"Model inference failed: {exc}") from exc

    def _validate_predicted_label(self, label: str) -> None:
        if label not in self.supported_labels:
            raise SignRecognizerError(
                f"Model predicted unsupported label '{label}'."
            )

    def predict_landmarks(self, landmarks: Sequence[Any]) -> PredictionResult:
        """Normalize 21 landmarks using training normalization and predict."""
        try:
            features = extract_landmark_features(landmarks)
        except LandmarkFeatureError as exc:
            raise SignRecognizerError(f"Invalid hand landmarks: {exc}") from exc
        return self.predict_features(features)


class PredictionSmoother:
    """Rolling window smoother that stabilizes frame-by-frame sign predictions."""

    def __init__(self, window_size: int = 8, min_consensus: int = 5) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if not 1 <= min_consensus <= window_size:
            raise ValueError("min_consensus must be between 1 and window_size.")

        self.window_size = window_size
        self.min_consensus = min_consensus
        self._window: Deque[str] = deque(maxlen=window_size)
        self.stable_label: Optional[str] = None

    def update(self, label: Optional[str]) -> Optional[str]:
        """Update the rolling window with a new label, or reset on None (no hand)."""
        if label is None:
            self.reset()
            return None

        self._window.append(label)
        valid_counts = Counter(
            lbl for lbl in self._window if lbl not in IGNORED_SIGNS
        )
        if not valid_counts:
            self.stable_label = None
            return None

        top_label, top_count = valid_counts.most_common(1)[0]
        self.stable_label = top_label if top_count >= self.min_consensus else None
        return self.stable_label

    def reset(self) -> None:
        """Clear prediction history and any displayed stable label."""
        self._window.clear()
        self.stable_label = None


class DuplicateSignGuard:
    """Prevents continuous holding of one sign from appending duplicate words."""

    def __init__(self, cooldown_seconds: float = 1.5) -> None:
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative.")
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_accepted_label: Optional[str] = None
        self._last_accepted_time: float = float("-inf")
        self._awaiting_reset: bool = False

    def should_accept(
        self,
        label: Optional[str],
        now: Optional[float] = None,
    ) -> bool:
        """Return True if ``label`` represents a new valid sign commitment."""
        if label is None or label in ("NO_SIGN", "NONE"):
            self._awaiting_reset = False
            return False
        if not label or label in IGNORED_SIGNS:
            return False

        current = time.perf_counter() if now is None else float(now)

        if label != self._last_accepted_label:
            self._last_accepted_label = label
            self._last_accepted_time = current
            self._awaiting_reset = True
            return True

        if self._awaiting_reset or (current - self._last_accepted_time) < self.cooldown_seconds:
            return False

        self._last_accepted_time = current
        self._awaiting_reset = True
        return True

    def notify_reset(self) -> None:
        """Signal a genuine break (no hand or NO_SIGN) so the same word can repeat."""
        self._awaiting_reset = False

    def clear(self) -> None:
        """Reset all duplicate tracking state."""
        self._last_accepted_label = None
        self._last_accepted_time = float("-inf")
        self._awaiting_reset = False


class SentenceBuilder:
    """Unified text buffer supporting static alphabet letters and dynamic words."""

    def __init__(self) -> None:
        self._chunks: List[str] = []

    @property
    def text(self) -> str:
        """Return the current text buffer contents."""
        return "".join(self._chunks)

    @staticmethod
    def _is_ignored(sign: Optional[str]) -> bool:
        if not sign:
            return True
        cleaned = sign.strip()
        return not cleaned or cleaned in IGNORED_SIGNS or cleaned.upper() in ("NO_SIGN", "NONE")

    def append_letter(self, letter: Optional[str]) -> bool:
        """Append a valid static letter (preserves contiguous letter spelling)."""
        if self._is_ignored(letter):
            return False
        assert letter is not None
        cleaned = letter.strip()
        # Separate a letter from a preceding multi-character word unless already spaced
        if self._chunks and len(self._chunks[-1].strip()) > 1 and not self.text.endswith(" "):
            self._chunks.append(f" {cleaned}")
        else:
            self._chunks.append(cleaned)
        return True

    def append_word(self, word: Optional[str]) -> bool:
        """Append a valid dynamic sign word with clean spacing."""
        if self._is_ignored(word):
            return False
        assert word is not None
        cleaned = word.strip().replace("_", " ")
        if not cleaned:
            return False
        if self._chunks and not self.text.endswith(" "):
            self._chunks.append(f" {cleaned}")
        else:
            self._chunks.append(cleaned)
        return True

    def append_sign(self, sign: Optional[str]) -> bool:
        """Append either a single static letter or a multi-character dynamic word."""
        if self._is_ignored(sign):
            return False
        assert sign is not None
        if len(sign.strip()) == 1:
            return self.append_letter(sign)
        return self.append_word(sign)

    def backspace(self) -> bool:
        """Remove the last character from the buffer if non-empty."""
        current = self.text
        if not current:
            return False
        updated = current[:-1]
        self._chunks = [updated] if updated else []
        return True

    def undo(self) -> bool:
        """Remove the last appended letter, space, or dynamic word."""
        if not self._chunks:
            return False
        last = self._chunks.pop()
        # If chunks was flattened by backspace, remove trailing token cleanly
        if len(self._chunks) == 0 and " " in last.strip():
            parts = last.rstrip().rsplit(" ", 1)
            if len(parts) == 2:
                self._chunks = [parts[0]]
        return True

    def insert_space(self) -> None:
        """Append a space character if buffer does not already end with one."""
        if not self.text.endswith(" "):
            self._chunks.append(" ")

    def clear(self) -> None:
        """Clear all text from the buffer."""
        self._chunks.clear()
