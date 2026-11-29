"""Phase 7.5 regression and reliability tests: cadence fix, camera recovery, stationary routing, session eval."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.evaluate_by_session import analyze_session_coverage
from src.camera import CameraError
from src.dynamic_sign_recognizer import DynamicSignRecognizer
from src.hand_detector import DetectedHand
from src.landmark_features import NUM_FEATURES
from src.mode_manager import ModeManager, SignMode
from src.motion_detector import MotionConfig, MotionDetector
from src.sign_recognizer import (
    DuplicateSignGuard,
    PredictionResult,
    PredictionSmoother,
)
from src.speech import SpeechManager
from src.ui import RecognitionSession


def _make_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [(offset + 0.02 * i, 0.01 * i, 0.0) for i in range(21)]


class TestPhase75Reliability(unittest.TestCase):
    """Automated reliability, bug-regression, and session-coverage tests."""

    def test_uncertain_does_not_reset_duplicate_guard(self) -> None:
        guard = DuplicateSignGuard(cooldown_seconds=0.5)
        self.assertTrue(guard.should_accept("HELLO", now=1.0))
        # A brief Uncertain dip must NOT unlock duplicate HELLO
        self.assertFalse(guard.should_accept("Uncertain", now=1.2))
        self.assertFalse(guard.should_accept("HELLO", now=2.0))
        # Only NO_SIGN / None / notify_reset unlocks re-signing after cooldown
        self.assertFalse(guard.should_accept("NO_SIGN", now=2.1))
        self.assertTrue(guard.should_accept("HELLO", now=2.2))

    @patch("src.ui.release_camera")
    @patch("src.ui.read_frame")
    @patch("src.ui.initialize_camera")
    def test_camera_loss_recovery_and_clean_shutdown(
        self,
        mock_init_cam: MagicMock,
        mock_read_frame: MagicMock,
        _mock_release: MagicMock,
    ) -> None:
        cap = MagicMock()
        cap.isOpened.return_value = True
        mock_init_cam.return_value = cap
        mock_read_frame.side_effect = [
            (False, None),
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
        ]

        mock_det = MagicMock()
        mock_det.detect.return_value = []
        mock_speech = SpeechManager(speak_fn=lambda _t: None)
        session = RecognitionSession(
            recognizer=MagicMock(),
            detector=mock_det,
            dynamic_recognizer=DynamicSignRecognizer(model_path="models/nonexistent.keras"),
            speech_manager=mock_speech,
        )

        session.start_camera()
        with self.assertRaises(CameraError):
            session.process_next_frame()

        session.stop_camera()
        self.assertFalse(session.is_running)

        # Recover cleanly by starting camera again
        session.start_camera()
        self.assertTrue(session.is_running)
        recovered = session.process_next_frame()
        self.assertIsNotNone(recovered)

        session.shutdown()
        self.assertFalse(session.is_running)
        mock_det.close.assert_called_once()

    def test_auto_mode_stationary_word_limitation_and_manual_dynamic_lock(self) -> None:
        auto_mgr = ModeManager(
            initial_mode=SignMode.AUTO,
            motion_detector=MotionDetector(MotionConfig()),
        )
        # Stationary pose (even if intended as a stationary word sign) stays in STATIC
        for idx in range(5):
            st = auto_mgr.update(_make_landmarks(offset=0.0), timestamp=0.1 * idx)
            self.assertEqual(st.active_mode, SignMode.STATIC)

        # Manual DYNAMIC locks to DYNAMIC even for stationary poses
        auto_mgr.set_mode(SignMode.DYNAMIC)
        st_dyn = auto_mgr.update(_make_landmarks(offset=0.0), timestamp=1.0)
        self.assertEqual(st_dyn.active_mode, SignMode.DYNAMIC)

    def test_session_coverage_detects_single_session_per_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for label, sid in (("HELLO", "s1"), ("THANK_YOU", "s2")):
                d = root / label
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{label}_1.json").write_text(
                    json.dumps(
                        {
                            "sample_id": f"{label}_1",
                            "label": label,
                            "sequence_length": 12,
                            "feature_count": NUM_FEATURES,
                            "session_id": sid,
                            "frames": [[0.1] * NUM_FEATURES for _ in range(12)],
                        }
                    ),
                    encoding="utf-8",
                )
            cov = analyze_session_coverage(root)
            self.assertFalse(cov["reliable_session_evaluation"])
            self.assertEqual(cov["single_session_labels"], ["HELLO", "THANK_YOU"])


if __name__ == "__main__":
    unittest.main()
