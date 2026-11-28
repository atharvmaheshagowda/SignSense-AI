"""Unit tests for src/dataset_collector.py."""

import csv
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from src.dataset_collector import CSV_HEADER, DatasetCollector, DatasetCollectorError
from src.hand_detector import DetectedHand
from src.landmark_features import NUM_FEATURES


def _valid_features(seed: float = 0.1) -> np.ndarray:
    return np.linspace(-0.5, 0.5, NUM_FEATURES, dtype=np.float64) + seed


def _valid_landmarks() -> list[SimpleNamespace]:
    return [SimpleNamespace(x=0.02 * i, y=0.01 * i, z=0.0) for i in range(21)]


class TestDatasetCollector(unittest.TestCase):
    """Tests for CSV writing/loading, sample validation, and count tracking."""

    def test_csv_writing_loading_and_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "landmarks.csv"

            collector = DatasetCollector(csv_path=csv_path)
            self.assertEqual(collector.total_samples, 0)

            count_a = collector.append_sample("a", _valid_features(0.01))
            count_b = collector.append_sample("B", _valid_features(0.02))
            self.assertEqual(count_a, 1)
            self.assertEqual(count_b, 1)
            self.assertEqual(collector.total_samples, 2)

            # Verify CSV has 64 columns (label + 63 features)
            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], CSV_HEADER)
            self.assertEqual(len(rows[0]), 64)
            self.assertEqual(len(rows[1]), 64)
            self.assertEqual(rows[1][0], "A")
            self.assertEqual(rows[2][0], "B")

            # New collector instance preserves existing records and counts
            collector2 = DatasetCollector(csv_path=csv_path)
            self.assertEqual(collector2.get_count("A"), 1)
            self.assertEqual(collector2.get_count("B"), 1)
            self.assertEqual(collector2.total_samples, 2)

            collector2.append_sample("A", _valid_features(0.03))
            self.assertEqual(collector2.get_count("A"), 2)
            self.assertEqual(collector2.total_samples, 3)

            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                rows_after = list(csv.reader(handle))
            self.assertEqual(len(rows_after), 4)  # header + 3 samples

    def test_rejects_unsupported_classes_and_invalid_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = DatasetCollector(csv_path=Path(tmpdir) / "landmarks.csv")

            for bad_label in ("J", "Z", "1", ""):
                with self.assertRaises(DatasetCollectorError):
                    collector.append_sample(bad_label, _valid_features())

            with self.assertRaises(DatasetCollectorError):
                collector.append_sample("A", [0.1] * 62)

            bad_nan = _valid_features()
            bad_nan[10] = math.nan
            with self.assertRaises(DatasetCollectorError):
                collector.append_sample("A", bad_nan)

            self.assertEqual(collector.total_samples, 0)

    def test_collect_from_frame_handles_no_hand_and_valid_hand(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_detector = MagicMock()
            collector = DatasetCollector(
                csv_path=Path(tmpdir) / "landmarks.csv",
                detector=mock_detector,
            )
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

            # No hand detected -> rejected cleanly
            mock_detector.detect.return_value = []
            saved, hands, err = collector.collect_from_frame(frame, "A", timestamp_ms=10)
            self.assertFalse(saved)
            self.assertEqual(hands, [])
            self.assertEqual(err, "No hand detected")
            self.assertEqual(collector.total_samples, 0)

            # Valid hand detected -> saved
            mock_detector.detect.return_value = [
                DetectedHand(landmarks=_valid_landmarks(), handedness="Right", score=0.95)
            ]
            saved, hands, err = collector.collect_from_frame(frame, "C", timestamp_ms=20)
            self.assertTrue(saved)
            self.assertIsNone(err)
            self.assertEqual(len(hands), 1)
            self.assertEqual(collector.get_count("C"), 1)


if __name__ == "__main__":
    unittest.main()
