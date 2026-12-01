"""Sequence-based dynamic sign recognition powered by a trained Keras LSTM model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from src.landmark_features import (
    LandmarkFeatureError,
    NUM_FEATURES,
    extract_landmark_features,
)
from src.sequence_buffer import SequenceBuffer
from src.sign_recognizer import PredictionResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DYNAMIC_MODEL_PATH = PROJECT_ROOT / "models" / "dynamic_sign_model.keras"
DEFAULT_DYNAMIC_METADATA_PATH = PROJECT_ROOT / "models" / "dynamic_sign_metadata.json"
DEFAULT_DYNAMIC_CONFIDENCE_THRESHOLD = 0.65
BACKGROUND_DYNAMIC_LABELS = frozenset({"NO_SIGN", "NONE"})


class DynamicSignRecognizerError(RuntimeError):
    """Raised when dynamic sign model loading, metadata validation, or inference fails."""


class DynamicSignRecognizer:
    """Loads a trained Keras LSTM model and predicts dynamic ASL signs from sequences."""

    def __init__(
        self,
        model_path: Optional[str | Path] = DEFAULT_DYNAMIC_MODEL_PATH,
        metadata_path: Optional[str | Path] = DEFAULT_DYNAMIC_METADATA_PATH,
        sequence_length: int = 45,
        min_sequence_length: int = 12,
        confidence_threshold: float = DEFAULT_DYNAMIC_CONFIDENCE_THRESHOLD,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise DynamicSignRecognizerError(
                f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold}."
            )

        self.model_path = Path(model_path) if model_path is not None else None
        self.metadata_path = Path(metadata_path) if metadata_path is not None else None
        self.confidence_threshold = float(confidence_threshold)

        self._model: Any = None
        self._compiled_infer: Any = None
        self.metadata: Optional[dict[str, Any]] = None
        self.class_labels: Tuple[str, ...] = ()
        self._mean: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._mask_value: float = 0.0

        max_len = sequence_length
        min_len = min_sequence_length

        if self.model_path is not None and self.model_path.is_file():
            if self.metadata_path is None or not self.metadata_path.is_file():
                raise DynamicSignRecognizerError(
                    f"Dynamic model metadata not found at '{self.metadata_path}'."
                )
            self.metadata = self._load_and_validate_metadata(self.metadata_path)
            self.class_labels = tuple(self.metadata["class_labels"])
            seq_cfg = self.metadata["sequence_length"]
            max_len = int(seq_cfg["max_sequence_length"])
            min_len = int(seq_cfg["min_sequence_length"])
            self._mask_value = float(seq_cfg.get("mask_value", 0.0))
            self._mean = np.asarray(self.metadata["scaling"]["mean"], dtype=np.float32)
            self._scale = np.asarray(self.metadata["scaling"]["scale"], dtype=np.float32)
            self._model = self._load_keras_model(self.model_path)
            self._compiled_infer = self._build_compiled_infer(self._model)

        self.sequence_length = max_len
        self.min_sequence_length = min_len
        self.sequence_buffer = SequenceBuffer(
            max_frames=max_len,
            min_frames=min_len,
            feature_count=NUM_FEATURES,
        )

    @staticmethod
    def _load_and_validate_metadata(metadata_path: Path) -> dict[str, Any]:
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DynamicSignRecognizerError(
                f"Failed to read dynamic metadata '{metadata_path}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise DynamicSignRecognizerError("Dynamic metadata must be a JSON object.")

        labels = data.get("class_labels")
        if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
            raise DynamicSignRecognizerError("Metadata 'class_labels' must be a non-empty list.")

        if data.get("input_feature_count") != NUM_FEATURES:
            raise DynamicSignRecognizerError(
                f"Metadata 'input_feature_count' must be {NUM_FEATURES}."
            )

        seq_cfg = data.get("sequence_length")
        if not isinstance(seq_cfg, dict) or "max_sequence_length" not in seq_cfg:
            raise DynamicSignRecognizerError("Metadata is missing 'sequence_length' config.")

        scaling = data.get("scaling")
        if not isinstance(scaling, dict):
            raise DynamicSignRecognizerError("Metadata is missing 'scaling' parameters.")
        mean = scaling.get("mean")
        scale = scaling.get("scale")
        if (
            not isinstance(mean, list)
            or not isinstance(scale, list)
            or len(mean) != NUM_FEATURES
            or len(scale) != NUM_FEATURES
        ):
            raise DynamicSignRecognizerError(
                f"Metadata scaling mean/scale must each have length {NUM_FEATURES}."
            )

        mean_arr = np.asarray(mean, dtype=np.float32)
        scale_arr = np.asarray(scale, dtype=np.float32)
        if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(scale_arr)):
            raise DynamicSignRecognizerError("Metadata scaling parameters contain non-finite values.")
        if np.any(scale_arr == 0.0):
            raise DynamicSignRecognizerError("Metadata scaling 'scale' contains zero.")

        return data

    @staticmethod
    def _load_keras_model(model_path: Path) -> Any:
        try:
            from tensorflow import keras

            return keras.models.load_model(model_path)
        except Exception as exc:
            raise DynamicSignRecognizerError(
                f"Failed to load dynamic Keras model '{model_path}': {exc}"
            ) from exc

    @property
    def is_trained(self) -> bool:
        """Return True if a trained temporal classifier is loaded."""
        return self._model is not None

    def push_landmarks(self, landmarks: Sequence[Any]) -> None:
        """Normalize 21 landmarks and append to the temporal sequence buffer."""
        try:
            features = extract_landmark_features(landmarks)
        except LandmarkFeatureError as exc:
            raise DynamicSignRecognizerError(f"Invalid landmarks: {exc}") from exc
        self.sequence_buffer.add_frame(features)

    def prepare_input_from_array(self, sequence: np.ndarray) -> np.ndarray:
        """Validate, scale, clip, and post-pad a (N, 63) feature array to (1, seq_len, 63)."""
        if self._mean is None or self._scale is None:
            raise DynamicSignRecognizerError("Dynamic scaling parameters are not loaded.")

        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != NUM_FEATURES:
            raise DynamicSignRecognizerError(
                f"Expected sequence shape (N, {NUM_FEATURES}), got {arr.shape}."
            )
        if arr.shape[0] < self.min_sequence_length:
            raise DynamicSignRecognizerError(
                f"Expected at least {self.min_sequence_length} frames, got {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise DynamicSignRecognizerError("Sequence features contain NaN or infinite values.")

        scaled = (arr - self._mean) / self._scale
        clipped = scaled[-self.sequence_length :]

        batch = np.full(
            (1, self.sequence_length, NUM_FEATURES),
            fill_value=self._mask_value,
            dtype=np.float32,
        )
        batch[0, : len(clipped), :] = clipped
        return batch

    def prepare_model_input(self) -> np.ndarray:
        """Apply training scaler to buffered frames and post-pad to (1, seq_len, 63)."""
        return self.prepare_input_from_array(self.sequence_buffer.to_array())

    @staticmethod
    def _build_compiled_infer(model: Any) -> Any:
        if not (callable(model) and isinstance(getattr(model, "layers", None), list)):
            return None
        import tensorflow as tf

        @tf.function(reduce_retracing=True)
        def _infer(inputs: tf.Tensor) -> tf.Tensor:
            return model(inputs, training=False)

        return _infer

    def _run_model_forward(self, model_input: np.ndarray) -> np.ndarray:
        """Run compiled tf.function forward pass for Keras models, or fallback to predict()."""
        if self._compiled_infer is not None:
            return np.asarray(self._compiled_infer(model_input).numpy(), dtype=np.float64)[0]
        if callable(self._model) and isinstance(getattr(self._model, "layers", None), list):
            out = self._model(model_input, training=False)
            return np.asarray(out, dtype=np.float64)[0]
        return np.asarray(self._model.predict(model_input, verbose=0), dtype=np.float64)[0]

    def _predict_from_array(self, raw_sequence: np.ndarray) -> PredictionResult:
        """Shared production prediction contract: scale, pad, forward-pass, validate probs."""
        model_input = self.prepare_input_from_array(raw_sequence)
        probs = np.asarray(self._run_model_forward(model_input), dtype=np.float64)

        if probs.ndim != 1 or probs.shape[0] != len(self.class_labels):
            raise DynamicSignRecognizerError(
                f"Dynamic model output shape {probs.shape} does not match "
                f"{len(self.class_labels)} class labels."
            )
        if not np.all(np.isfinite(probs)):
            raise DynamicSignRecognizerError(
                "Dynamic model output contains NaN or infinite probabilities."
            )
        prob_sum = float(np.sum(probs))
        if np.any(probs < -1e-5) or abs(prob_sum - 1.0) > 0.05:
            raise DynamicSignRecognizerError(
                f"Dynamic model output probabilities are invalid (sum={prob_sum:.4f})."
            )

        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        raw_label = self.class_labels[best_idx]

        # NO_SIGN is a background/rejection class: never report as a valid word.
        if raw_label in BACKGROUND_DYNAMIC_LABELS:
            return PredictionResult(
                label="NO_SIGN",
                raw_label=raw_label,
                score=best_prob,
                score_type="probability",
                is_confident=False,
            )

        confident = best_prob >= self.confidence_threshold
        return PredictionResult(
            label=raw_label if confident else "Uncertain",
            raw_label=raw_label,
            score=best_prob,
            score_type="probability",
            is_confident=confident,
        )

    def predict_feature_sequence(
        self, feature_sequence: Sequence[Sequence[float]] | np.ndarray
    ) -> PredictionResult:
        """Predict from an explicit (N, 63) feature sequence using production preprocessing."""
        if not self.is_trained:
            return PredictionResult(
                label="Not Trained",
                raw_label="Dynamic model not trained yet",
                score=None,
                score_type="none",
                is_confident=False,
            )
        try:
            arr = np.asarray(feature_sequence, dtype=np.float32)
            return self._predict_from_array(arr)
        except DynamicSignRecognizerError:
            raise
        except Exception as exc:
            raise DynamicSignRecognizerError(f"Dynamic inference failed: {exc}") from exc

    def predict_sequence(self) -> PredictionResult:
        """Predict from the buffered landmark sequence without fabricating outputs."""
        if not self.is_trained:
            return PredictionResult(
                label="Not Trained",
                raw_label="Dynamic model not trained yet",
                score=None,
                score_type="none",
                is_confident=False,
            )

        if not self.sequence_buffer.is_ready:
            return PredictionResult(
                label="Collecting...",
                raw_label="Collecting sequence",
                score=None,
                score_type="none",
                is_confident=False,
            )

        try:
            return self._predict_from_array(self.sequence_buffer.to_array())
        except DynamicSignRecognizerError:
            raise
        except Exception as exc:
            raise DynamicSignRecognizerError(f"Dynamic inference failed: {exc}") from exc

    def reset(self) -> None:
        """Clear buffered sequence frames."""
        self.sequence_buffer.clear()
