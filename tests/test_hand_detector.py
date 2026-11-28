"""Unit tests for src/hand_detector.py."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.hand_detector import DetectedHand, HandDetector, HandDetectorError


def _make_fake_landmarks(count: int = 21) -> list[SimpleNamespace]:
    return [SimpleNamespace(x=0.1 * i, y=0.2, z=0.0) for i in range(count)]


class TestHandDetector(unittest.TestCase):
    """Tests for MediaPipe Tasks hand detection without requiring a physical webcam."""

    def test_missing_model_asset_raises(self) -> None:
        missing_path = Path("models") / "does_not_exist_12345.task"
        with self.assertRaises(HandDetectorError):
            HandDetector(model_path=missing_path)

    @patch("src.hand_detector.vision.HandLandmarker.create_from_options")
    @patch("src.hand_detector.Path.is_file", return_value=True)
    def test_init_failure_wraps_error(
        self, _mock_is_file: MagicMock, mock_create: MagicMock
    ) -> None:
        mock_create.side_effect = RuntimeError("bad model")
        with self.assertRaises(HandDetectorError):
            HandDetector(model_path="models/hand_landmarker.task")

    @patch("src.hand_detector.mp.Image")
    @patch("src.hand_detector.vision.HandLandmarker.create_from_options")
    @patch("src.hand_detector.Path.is_file", return_value=True)
    def test_detect_two_hands_and_handedness(
        self,
        _mock_is_file: MagicMock,
        mock_create: MagicMock,
        mock_mp_image: MagicMock,
    ) -> None:
        mock_landmarker = MagicMock()
        mock_landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[_make_fake_landmarks(21), _make_fake_landmarks(21)],
            handedness=[
                [SimpleNamespace(category_name="Left", score=0.98)],
                [SimpleNamespace(category_name="Right", score=0.95)],
            ],
        )
        mock_create.return_value = mock_landmarker

        detector = HandDetector(model_path="models/hand_landmarker.task", max_num_hands=2)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        hands = detector.detect(frame, timestamp_ms=100)

        self.assertEqual(len(hands), 2)
        self.assertEqual(len(hands[0].landmarks), 21)
        self.assertEqual(len(hands[1].landmarks), 21)
        self.assertEqual(hands[0].handedness, "Left")
        self.assertEqual(hands[1].handedness, "Right")
        self.assertAlmostEqual(hands[0].score, 0.98)
        mock_mp_image.assert_called_once()

        # Monotonic timestamp enforcement when same or smaller timestamp is passed
        detector.detect(frame, timestamp_ms=100)
        second_call_ts = mock_landmarker.detect_for_video.call_args_list[1][0][1]
        self.assertEqual(second_call_ts, 101)

        detector.close()
        mock_landmarker.close.assert_called_once()

    @patch("src.hand_detector.mp.Image")
    @patch("src.hand_detector.vision.HandLandmarker.create_from_options")
    @patch("src.hand_detector.Path.is_file", return_value=True)
    def test_detect_no_hands(
        self,
        _mock_is_file: MagicMock,
        mock_create: MagicMock,
        _mock_mp_image: MagicMock,
    ) -> None:
        mock_landmarker = MagicMock()
        mock_landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[],
            handedness=[],
        )
        mock_create.return_value = mock_landmarker

        detector = HandDetector(model_path="models/hand_landmarker.task")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        hands = detector.detect(frame, timestamp_ms=50)
        self.assertEqual(hands, [])

    @patch("src.hand_detector.vision.drawing_utils.draw_landmarks")
    @patch("src.hand_detector.vision.HandLandmarker.create_from_options")
    @patch("src.hand_detector.Path.is_file", return_value=True)
    def test_draw_landmarks_calls_mediapipe_drawing_utils(
        self,
        _mock_is_file: MagicMock,
        mock_create: MagicMock,
        mock_draw_landmarks: MagicMock,
    ) -> None:
        mock_create.return_value = MagicMock()
        detector = HandDetector(model_path="models/hand_landmarker.task")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        hands = [DetectedHand(landmarks=_make_fake_landmarks(21), handedness="Right", score=0.9)]

        out = detector.draw_landmarks(frame, hands)

        self.assertIs(out, frame)
        mock_draw_landmarks.assert_called_once()


if __name__ == "__main__":
    unittest.main()
