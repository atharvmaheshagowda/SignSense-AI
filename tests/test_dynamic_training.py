"""Unit tests for dynamic dataset validation, preprocessing, metadata, and inference."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.inspect_dynamic_dataset import inspect_dynamic_dataset
from scripts.train_dynamic_model import (
    DynamicTrainingError,
    fit_sequence_scaler,
    load_validated_sequences,
    split_sequences,
    transform_and_pad_sequences,
)
from src.dynamic_sign_recognizer import (
    DynamicSignRecognizer,
    DynamicSignRecognizerError,
)
from src.landmark_features import NUM_FEATURES


def _write_json_sample(
    root: Path,
    label: str,
    sample_id: str,
    seq_len: int,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    base = np.zeros(NUM_FEATURES, dtype=np.float32)
    base[len(label) % NUM_FEATURES] = 1.0
    frames = (base + rng.normal(0.0, 0.05, size=(seq_len, NUM_FEATURES))).tolist()

    label_dir = root / label
    label_dir.mkdir(parents=True, exist_ok=True)
    path = label_dir / f"{sample_id}.json"
    path.write_text(
        json.dumps(
            {
                "sample_id": sample_id,
                "label": label,
                "sequence_length": seq_len,
                "feature_count": NUM_FEATURES,
                "timestamp": "2026-11-29T00:00:00+00:00",
                "session_id": "test_session",
                "frames": frames,
            }
        ),
        encoding="utf-8",
    )
    return path


class TestDynamicTrainingAndInference(unittest.TestCase):
    """Tests for dynamic inspection, preprocessing, metadata, and inference shape."""

    def test_inspector_reports_corrupted_and_valid_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_json_sample(root, "HELLO", "HELLO_1", 15, seed=1)
            _write_json_sample(root, "NO_SIGN", "NO_SIGN_1", 20, seed=2)

            # Corrupted JSON file
            (root / "HELLO" / "broken.json").write_text("{not valid json", encoding="utf-8")
            # Wrong feature dimension
            (root / "HELLO" / "wrong_dim.json").write_text(
                json.dumps(
                    {
                        "sample_id": "BAD_DIM",
                        "label": "HELLO",
                        "sequence_length": 1,
                        "frames": [[0.1, 0.2]],
                    }
                ),
                encoding="utf-8",
            )

            report = inspect_dynamic_dataset(root)
            self.assertEqual(report["total_valid_samples"], 2)
            self.assertEqual(report["corrupted_samples"], 2)
            self.assertEqual(len(report["invalid_json_files"]), 1)
            self.assertEqual(len(report["wrong_dim_files"]), 1)

            with self.assertRaises(DynamicTrainingError):
                load_validated_sequences(root)

    def test_sequence_splitting_scaling_and_post_padding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for idx in range(10):
                _write_json_sample(root, "HELLO", f"H_{idx}", 14 + (idx % 4), seed=idx)
                _write_json_sample(root, "NO_SIGN", f"N_{idx}", 16 + (idx % 3), seed=100 + idx)

            seqs, labels, class_labels, _ = load_validated_sequences(root, min_samples_per_class=5)
            self.assertEqual(class_labels, ["HELLO", "NO_SIGN"])
            X_tr, X_val, X_te, y_tr, y_val, y_te = split_sequences(seqs, labels, random_seed=42)
            self.assertEqual(len(X_tr), 14)
            self.assertEqual(len(X_val), 3)
            self.assertEqual(len(X_te), 3)

            mean, scale = fit_sequence_scaler(X_tr)
            self.assertEqual(mean.shape, (NUM_FEATURES,))
            self.assertEqual(scale.shape, (NUM_FEATURES,))

            padded = transform_and_pad_sequences(X_val, mean, scale, max_sequence_length=25)
            self.assertEqual(padded.shape, (3, 25, NUM_FEATURES))
            # Post-padded tail timesteps must remain exact mask_value (0.0)
            last_seq_len = len(X_val[0])
            np.testing.assert_allclose(padded[0, last_seq_len:, :], 0.0)

    def test_dynamic_recognizer_metadata_and_inference_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "dynamic_sign_model.keras"
            meta_path = tmp / "dynamic_sign_metadata.json"
            model_path.write_text("placeholder", encoding="utf-8")

            meta_path.write_text(
                json.dumps(
                    {
                        "class_labels": ["HELLO", "NO_SIGN", "THANK_YOU"],
                        "input_feature_count": NUM_FEATURES,
                        "sequence_length": {
                            "max_sequence_length": 20,
                            "min_sequence_length": 4,
                            "padding": "post",
                            "mask_value": 0.0,
                        },
                        "scaling": {
                            "mean": [0.0] * NUM_FEATURES,
                            "scale": [1.0] * NUM_FEATURES,
                        },
                    }
                ),
                encoding="utf-8",
            )

            mock_keras_model = MagicMock()
            mock_keras_model.predict.return_value = np.array([[0.10, 0.05, 0.85]])

            with patch.object(
                DynamicSignRecognizer, "_load_keras_model", return_value=mock_keras_model
            ):
                recognizer = DynamicSignRecognizer(
                    model_path=model_path,
                    metadata_path=meta_path,
                    confidence_threshold=0.60,
                )

                self.assertTrue(recognizer.is_trained)
                self.assertEqual(recognizer.sequence_length, 20)

                # Below min_sequence_length -> Collecting...
                for _ in range(3):
                    recognizer.sequence_buffer.add_frame(np.ones(NUM_FEATURES))
                res_early = recognizer.predict_sequence()
                self.assertEqual(res_early.label, "Collecting...")

                # At min_sequence_length -> predicts with (1, 20, 63) input shape
                recognizer.sequence_buffer.add_frame(np.ones(NUM_FEATURES))
                res = recognizer.predict_sequence()
                self.assertEqual(res.label, "THANK_YOU")
                self.assertTrue(res.is_confident)
                self.assertEqual(res.score_type, "probability")
                self.assertAlmostEqual(res.score or 0.0, 0.85)
                called_arr = mock_keras_model.predict.call_args[0][0]
                self.assertEqual(called_arr.shape, (1, 20, NUM_FEATURES))
                np.testing.assert_allclose(called_arr[0, 4:, :], 0.0)

                # Below threshold -> Uncertain
                mock_keras_model.predict.return_value = np.array([[0.40, 0.35, 0.25]])
                res_low = recognizer.predict_sequence()
                self.assertEqual(res_low.label, "Uncertain")
                self.assertFalse(res_low.is_confident)

            # Invalid metadata scaling length raises DynamicSignRecognizerError
            meta_path.write_text(
                json.dumps(
                    {
                        "class_labels": ["HELLO"],
                        "input_feature_count": NUM_FEATURES,
                        "sequence_length": {"max_sequence_length": 20, "min_sequence_length": 4},
                        "scaling": {"mean": [0.0] * 10, "scale": [1.0] * 10},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(DynamicSignRecognizerError):
                DynamicSignRecognizer(model_path=model_path, metadata_path=meta_path)


if __name__ == "__main__":
    unittest.main()
