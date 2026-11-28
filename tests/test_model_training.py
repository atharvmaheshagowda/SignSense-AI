"""Unit tests for scripts/train_model.py."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np

from scripts.train_model import (
    DatasetValidationError,
    load_and_validate_dataset,
    split_dataset,
    train_and_evaluate,
)
from src.dataset_collector import CSV_HEADER
from src.landmark_features import ASL_STATIC_CLASSES, NUM_FEATURES


def _write_synthetic_dataset(
    csv_path: Path,
    classes: tuple[str, ...] = ASL_STATIC_CLASSES,
    samples_per_class: int = 20,
    seed: int = 123,
) -> None:
    rng = np.random.default_rng(seed)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for cls_idx, label in enumerate(classes):
            center = np.zeros(NUM_FEATURES, dtype=np.float64)
            center[cls_idx % NUM_FEATURES] = 1.0
            center[(cls_idx * 2) % NUM_FEATURES] = -0.5
            for _ in range(samples_per_class):
                sample = center + rng.normal(0.0, 0.05, size=NUM_FEATURES)
                writer.writerow([label] + [f"{v:.6f}" for v in sample])


class TestModelTraining(unittest.TestCase):
    """Tests for dataset validation, splitting, training, and model export."""

    def test_dataset_validation_rejects_missing_classes_and_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad.csv"
            _write_synthetic_dataset(bad_csv, classes=("A", "B"), samples_per_class=10)
            with self.assertRaises(DatasetValidationError):
                load_and_validate_dataset(bad_csv)

            nan_csv = Path(tmpdir) / "nan.csv"
            _write_synthetic_dataset(nan_csv, samples_per_class=10)
            with nan_csv.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(["A"] + ["nan"] * NUM_FEATURES)
            with self.assertRaises(DatasetValidationError):
                load_and_validate_dataset(nan_csv)

    def test_stratified_split_proportions_and_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "landmarks.csv"
            _write_synthetic_dataset(csv_path, samples_per_class=20)
            X, y, summary = load_and_validate_dataset(csv_path)

            self.assertEqual(summary["total_samples"], 24 * 20)
            s1 = split_dataset(X, y, random_seed=42)
            s2 = split_dataset(X, y, random_seed=42)

            X_tr, X_val, X_te, y_tr, y_val, y_te = s1
            self.assertEqual(len(X_tr), int(round(0.70 * len(X))))
            self.assertEqual(len(X_val), int(round(0.15 * len(X))))
            self.assertEqual(len(X_te), int(round(0.15 * len(X))))
            self.assertEqual(set(y_tr), set(ASL_STATIC_CLASSES))
            self.assertEqual(set(y_val), set(ASL_STATIC_CLASSES))
            self.assertEqual(set(y_te), set(ASL_STATIC_CLASSES))
            np.testing.assert_array_equal(X_tr, s2[0])
            np.testing.assert_array_equal(y_te, s2[5])

    def test_train_save_load_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "landmarks.csv"
            model_path = tmp / "models" / "sign_classifier.joblib"
            meta_path = tmp / "models" / "model_metadata.json"
            reports_dir = tmp / "reports"

            _write_synthetic_dataset(csv_path, samples_per_class=20)
            result = train_and_evaluate(
                csv_path=csv_path,
                model_output_path=model_path,
                metadata_output_path=meta_path,
                reports_dir=reports_dir,
                random_seed=42,
            )

            self.assertTrue(model_path.is_file())
            self.assertTrue(meta_path.is_file())
            self.assertTrue((reports_dir / "confusion_matrix.png").is_file())
            self.assertTrue((reports_dir / "evaluation_report.txt").is_file())
            self.assertGreater(result["test_metrics"]["accuracy"], 0.85)

            loaded_model = joblib.load(model_path)
            X_sample = np.zeros((3, NUM_FEATURES), dtype=np.float64)
            preds = loaded_model.predict(X_sample)
            self.assertEqual(preds.shape, (3,))
            for pred in preds:
                self.assertIn(pred, ASL_STATIC_CLASSES)

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["feature_count"], NUM_FEATURES)
            self.assertEqual(meta["supported_labels"], list(ASL_STATIC_CLASSES))
            self.assertEqual(meta["random_seed"], 42)


if __name__ == "__main__":
    unittest.main()
