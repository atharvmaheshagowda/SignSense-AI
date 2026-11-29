"""Unit tests for DynamicDatasetCollector and dynamic collection integration."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.dynamic_dataset_collector import (
    DynamicDatasetCollector,
    DynamicDatasetError,
)
from src.hand_detector import DetectedHand
from src.landmark_features import NUM_FEATURES
from src.ui import RecognitionSession


def _make_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [(offset + 0.02 * i, 0.01 * i, 0.0) for i in range(21)]


class TestDynamicDatasetCollector(unittest.TestCase):
    """Tests for sequence recording, validation, JSON storage, and statistics."""

    def test_save_valid_sequence_and_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = DynamicDatasetCollector(
                data_dir=tmpdir,
                max_frames=20,
                min_frames=5,
                max_duration_seconds=5.0,
                session_id="test_session",
            )
            cleaned = collector.start_recording("hello", now=0.0)
            self.assertEqual(cleaned, "HELLO")
            self.assertTrue(collector.is_recording)

            for i in range(6):
                added, should_stop, warn = collector.record_landmarks(
                    _make_landmarks(offset=0.01 * i), now=0.1 * (i + 1)
                )
                self.assertTrue(added)
                self.assertFalse(should_stop)
                self.assertIsNone(warn)

            saved_path = collector.stop_and_save()
            self.assertTrue(saved_path.is_file())
            self.assertFalse(collector.is_recording)
            self.assertEqual(collector.get_label_count("HELLO"), 1)

            payload = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["label"], "HELLO")
            self.assertEqual(payload["sequence_length"], 6)
            self.assertEqual(payload["feature_count"], NUM_FEATURES)
            self.assertEqual(payload["session_id"], "test_session")
            self.assertEqual(len(payload["frames"]), 6)
            self.assertEqual(len(payload["frames"][0]), NUM_FEATURES)

            # New collector instance scans existing files accurately
            collector2 = DynamicDatasetCollector(data_dir=tmpdir)
            stats = collector2.get_statistics()
            self.assertEqual(stats["total_samples"], 1)
            self.assertEqual(stats["counts"], {"HELLO": 1})

    def test_rejects_empty_incomplete_duplicate_and_invalid_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = DynamicDatasetCollector(data_dir=tmpdir, max_frames=20, min_frames=5)

            for bad_label in ("", "   ", "../bad", "a/b"):
                with self.assertRaises(DynamicDatasetError):
                    collector.start_recording(bad_label)

            # NONE normalizes to NO_SIGN
            self.assertEqual(collector.normalize_label("none"), "NO_SIGN")

            # Empty/incomplete sequence is rejected and not saved
            collector.start_recording("HELLO", now=0.0)
            collector.record_landmarks(_make_landmarks(0.1), now=0.1)
            with self.assertRaises(DynamicDatasetError):
                collector.stop_and_save()
            self.assertEqual(collector.get_label_count("HELLO"), 0)

            # Duplicate exact sequence is rejected
            collector.start_recording("YES", now=1.0)
            for i in range(5):
                collector.record_landmarks(_make_landmarks(0.05 * i), now=1.1 + 0.1 * i)
            collector.stop_and_save()

            collector.start_recording("YES", now=2.0)
            for i in range(5):
                collector.record_landmarks(_make_landmarks(0.05 * i), now=2.1 + 0.1 * i)
            with self.assertRaises(DynamicDatasetError):
                collector.stop_and_save()
            self.assertEqual(collector.get_label_count("YES"), 1)

    def test_no_hand_frames_skipped_and_duration_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = DynamicDatasetCollector(
                data_dir=tmpdir, max_frames=20, min_frames=5, max_duration_seconds=1.0
            )
            collector.start_recording("NO_SIGN", now=10.0)

            # No-hand frame is skipped safely
            added, should_stop, warn = collector.record_landmarks(None, now=10.2)
            self.assertFalse(added)
            self.assertFalse(should_stop)
            self.assertIn("No hand", warn or "")
            self.assertEqual(collector.frame_count, 0)

            # Exceeding max_duration_seconds signals auto-stop
            added, should_stop, _ = collector.record_landmarks(_make_landmarks(), now=11.1)
            self.assertFalse(added)
            self.assertTrue(should_stop)

    @patch("src.ui.read_frame")
    @patch("src.ui.initialize_camera")
    def test_session_pauses_prediction_during_dynamic_recording(
        self, mock_init_cam: MagicMock, mock_read_frame: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = True
            mock_init_cam.return_value = mock_cap
            mock_read_frame.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))

            mock_detector = MagicMock()
            mock_detector.detect.return_value = [
                DetectedHand(landmarks=_make_landmarks(0.1), handedness="Right", score=0.95)
            ]
            mock_recognizer = MagicMock()
            collector = DynamicDatasetCollector(data_dir=tmpdir, max_frames=10, min_frames=3)

            session = RecognitionSession(
                recognizer=mock_recognizer,
                detector=mock_detector,
                dynamic_collector=collector,
            )
            session.start_camera()
            session.start_dynamic_recording("Z")

            state = session.process_next_frame()
            assert state is not None
            self.assertTrue(state.is_recording)
            self.assertEqual(state.recording_label, "Z")
            self.assertEqual(state.recording_frames, 1)
            mock_recognizer.predict_landmarks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
