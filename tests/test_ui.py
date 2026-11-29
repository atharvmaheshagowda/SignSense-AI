"""Unit tests for UI-independent RecognitionSession logic in src/ui.py."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.camera import CameraError
from src.dynamic_sign_recognizer import DynamicSignRecognizer
from src.hand_detector import DetectedHand
from src.mode_manager import ModeManager, SignMode
from src.sign_recognizer import PredictionResult, PredictionSmoother, SentenceBuilder
from src.ui import RecognitionSession


class TestRecognitionSession(unittest.TestCase):
    """Tests for RecognitionSession without requiring a physical webcam or display."""

    @patch("src.ui.release_camera")
    @patch("src.ui.initialize_camera")
    def test_start_stop_and_no_duplicate_open(
        self, mock_init_cam: MagicMock, mock_release_cam: MagicMock
    ) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_init_cam.return_value = mock_cap

        mock_recognizer = MagicMock()
        mock_detector = MagicMock()
        session = RecognitionSession(recognizer=mock_recognizer, detector=mock_detector)

        self.assertFalse(session.is_running)
        session.start_camera()
        self.assertTrue(session.is_running)
        mock_init_cam.assert_called_once_with(camera_index=0)

        # Calling start_camera again does not reopen the webcam
        session.start_camera()
        mock_init_cam.assert_called_once()

        session.stop_camera()
        self.assertFalse(session.is_running)
        mock_release_cam.assert_called_once_with(mock_cap)

        session.shutdown()
        mock_detector.close.assert_called_once()

    @patch("src.ui.read_frame")
    @patch("src.ui.initialize_camera")
    def test_process_frame_with_hand_and_no_hand_reset(
        self, mock_init_cam: MagicMock, mock_read_frame: MagicMock
    ) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_init_cam.return_value = mock_cap

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_read_frame.return_value = (True, frame)

        mock_detector = MagicMock()
        mock_detector.detect.return_value = [
            DetectedHand(landmarks=[MagicMock()] * 21, handedness="Right", score=0.95)
        ]

        mock_recognizer = MagicMock()
        mock_recognizer.predict_landmarks.return_value = PredictionResult(
            label="A",
            raw_label="A",
            score=0.96,
            score_type="probability",
            is_confident=True,
        )

        smoother = PredictionSmoother(window_size=3, min_consensus=2)
        builder = SentenceBuilder()
        session = RecognitionSession(
            recognizer=mock_recognizer,
            detector=mock_detector,
            smoother=smoother,
            sentence_builder=builder,
        )
        session.start_camera()

        state1 = session.process_next_frame()
        self.assertIsNotNone(state1)
        assert state1 is not None
        self.assertIsNone(state1.stable_label)
        self.assertEqual(state1.confidence_text, "96.0%")

        state2 = session.process_next_frame()
        assert state2 is not None
        self.assertEqual(state2.stable_label, "A")
        self.assertEqual(state2.prediction_status, "Stable")

        # No hand detected resets smoother immediately
        mock_detector.detect.return_value = []
        state3 = session.process_next_frame()
        assert state3 is not None
        self.assertIsNone(state3.stable_label)
        self.assertEqual(state3.hand_status, "No hand detected")
        self.assertEqual(state3.prediction_status, "No hand detected")

    @patch("src.ui.read_frame", return_value=(False, None))
    @patch("src.ui.initialize_camera")
    def test_process_frame_read_failure_raises_camera_error(
        self, mock_init_cam: MagicMock, _mock_read: MagicMock
    ) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_init_cam.return_value = mock_cap

        session = RecognitionSession(recognizer=MagicMock(), detector=MagicMock())
        session.start_camera()
        with self.assertRaises(CameraError):
            session.process_next_frame()

    @patch("src.ui.read_frame")
    @patch("src.ui.initialize_camera")
    def test_mode_switching_clears_buffers_and_routes_pipelines(
        self, mock_init_cam: MagicMock, mock_read_frame: MagicMock
    ) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_init_cam.return_value = mock_cap
        mock_read_frame.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))

        landmarks = [(0.02 * i, 0.01 * i, 0.0) for i in range(21)]
        mock_detector = MagicMock()
        mock_detector.detect.return_value = [
            DetectedHand(landmarks=landmarks, handedness="Right", score=0.95)
        ]

        mock_recognizer = MagicMock()
        mock_recognizer.predict_landmarks.return_value = PredictionResult(
            label="A", raw_label="A", score=0.95, score_type="probability", is_confident=True
        )

        dyn = DynamicSignRecognizer(model_path="models/nonexistent_dyn.joblib")
        smoother = PredictionSmoother(window_size=3, min_consensus=1)
        session = RecognitionSession(
            recognizer=mock_recognizer,
            detector=mock_detector,
            smoother=smoother,
            dynamic_recognizer=dyn,
            mode_manager=ModeManager(initial_mode=SignMode.STATIC),
        )
        session.start_camera()

        static_state = session.process_next_frame()
        assert static_state is not None
        self.assertEqual(static_state.selected_mode, "STATIC")
        self.assertEqual(static_state.active_mode, "STATIC")
        self.assertEqual(static_state.stable_label, "A")

        # Switching to DYNAMIC clears static smoother and routes to dynamic pipeline
        session.set_mode(SignMode.DYNAMIC)
        self.assertIsNone(smoother.stable_label)

        dyn_state = session.process_next_frame()
        assert dyn_state is not None
        self.assertEqual(dyn_state.selected_mode, "DYNAMIC")
        self.assertEqual(dyn_state.active_mode, "DYNAMIC")
        self.assertEqual(dyn_state.prediction_status, "Dynamic model not trained yet")
        self.assertIsNone(dyn_state.stable_label)


if __name__ == "__main__":
    unittest.main()
