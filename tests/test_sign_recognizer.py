"""Unit tests for src/sign_recognizer.py."""

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.landmark_features import ASL_STATIC_CLASSES, NUM_FEATURES
from src.sign_recognizer import (
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)


def _create_dummy_model_and_metadata(
    directory: Path,
    *,
    probability: bool = True,
    labels: tuple[str, ...] = ASL_STATIC_CLASSES,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    X_list = []
    y_list = []
    for idx, label in enumerate(labels):
        center = np.zeros(NUM_FEATURES, dtype=np.float64)
        center[idx % NUM_FEATURES] = 2.0
        for _ in range(5):
            X_list.append(center + rng.normal(0.0, 0.05, size=NUM_FEATURES))
            y_list.append(label)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", probability=probability, random_state=7)),
        ]
    )
    model.fit(np.asarray(X_list), np.asarray(y_list))

    model_path = directory / "sign_classifier.joblib"
    meta_path = directory / "model_metadata.json"
    joblib.dump(model, model_path)
    meta_path.write_text(
        json.dumps(
            {
                "selected_model_type": "SVC (RBF)",
                "supported_labels": list(labels),
                "feature_count": NUM_FEATURES,
            }
        ),
        encoding="utf-8",
    )
    return model_path, meta_path


class TestSignRecognizer(unittest.TestCase):
    """Tests for model loading, metadata validation, confidence, smoothing, and text buffer."""

    def test_load_predict_and_confidence_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _create_dummy_model_and_metadata(Path(tmpdir))
            recognizer = SignRecognizer(
                model_path=model_path,
                metadata_path=meta_path,
                confidence_threshold=0.50,
            )

            # Input near class "A" (index 0)
            feat_a = np.zeros(NUM_FEATURES, dtype=np.float64)
            feat_a[0] = 2.0
            res = recognizer.predict_features(feat_a)
            self.assertEqual(res.raw_label, "A")
            self.assertEqual(res.score_type, "probability")
            self.assertIn(res.raw_label, ASL_STATIC_CLASSES)

            # Very high threshold forces "Uncertain"
            strict = SignRecognizer(
                model_path=model_path,
                metadata_path=meta_path,
                confidence_threshold=0.9999,
            )
            res_strict = strict.predict_features(feat_a)
            self.assertEqual(res_strict.label, "Uncertain")
            self.assertFalse(res_strict.is_confident)

    def test_decision_function_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _create_dummy_model_and_metadata(
                Path(tmpdir), probability=False
            )
            recognizer = SignRecognizer(model_path=model_path, metadata_path=meta_path)
            feat = np.zeros(NUM_FEATURES, dtype=np.float64)
            feat[1] = 2.0
            res = recognizer.predict_features(feat)
            self.assertEqual(res.score_type, "decision_score")
            self.assertIsNotNone(res.score)

    def test_metadata_validation_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _create_dummy_model_and_metadata(tmp)

            # Missing model
            with self.assertRaises(SignRecognizerError):
                SignRecognizer(model_path=tmp / "missing.joblib", metadata_path=meta_path)

            # Unsupported label in metadata (e.g. J)
            bad_meta = tmp / "bad_meta.json"
            bad_meta.write_text(
                json.dumps(
                    {
                        "selected_model_type": "SVC (RBF)",
                        "supported_labels": ["A", "J"],
                        "feature_count": NUM_FEATURES,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SignRecognizerError):
                SignRecognizer(model_path=model_path, metadata_path=bad_meta)

            # Invalid feature length or NaN
            recognizer = SignRecognizer(model_path=model_path, metadata_path=meta_path)
            with self.assertRaises(SignRecognizerError):
                recognizer.predict_features([0.0] * 10)
            bad_feat = [0.0] * NUM_FEATURES
            bad_feat[0] = math.nan
            with self.assertRaises(SignRecognizerError):
                recognizer.predict_features(bad_feat)

            # Invalid landmarks
            with self.assertRaises(SignRecognizerError):
                recognizer.predict_landmarks([SimpleNamespace(x=0.0, y=0.0, z=0.0)])

    def test_prediction_smoothing_and_no_hand_reset(self) -> None:
        smoother = PredictionSmoother(window_size=5, min_consensus=3)
        self.assertIsNone(smoother.update("A"))
        self.assertIsNone(smoother.update("A"))
        self.assertEqual(smoother.update("A"), "A")

        # No hand resets immediately
        self.assertIsNone(smoother.update(None))
        self.assertIsNone(smoother.stable_label)

        # Uncertain does not become a stable letter
        for _ in range(4):
            self.assertIsNone(smoother.update("Uncertain"))

    def test_sentence_builder(self) -> None:
        builder = SentenceBuilder()
        self.assertEqual(builder.text, "")
        self.assertFalse(builder.append_letter(None))
        self.assertFalse(builder.append_letter("Uncertain"))

        self.assertTrue(builder.append_letter("H"))
        self.assertTrue(builder.append_letter("I"))
        self.assertEqual(builder.text, "HI")

        builder.insert_space()
        self.assertEqual(builder.text, "HI ")

        self.assertTrue(builder.backspace())
        self.assertEqual(builder.text, "HI")

        builder.clear()
        self.assertEqual(builder.text, "")
        self.assertFalse(builder.backspace())


if __name__ == "__main__":
    unittest.main()
