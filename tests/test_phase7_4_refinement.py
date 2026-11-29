"""Unit tests for Phase 7.4 refinement: NO_SIGN suppression, duplicate guard, sentence builder, speech, cadence."""

import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.dynamic_sign_recognizer import DynamicSignRecognizer
from src.hand_detector import DetectedHand
from src.landmark_features import NUM_FEATURES
from src.mode_manager import ModeManager, SignMode
from src.sign_recognizer import (
    DuplicateSignGuard,
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
)
from src.speech import SpeechManager
from src.ui import RecognitionSession


def _make_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [(offset + 0.02 * i, 0.01 * i, 0.0) for i in range(21)]


class TestPhase74Refinement(unittest.TestCase):
    """Tests for NO_SIGN handling, duplicate prevention, speech queue, sentence builder, and cadence."""

    def test_no_sign_suppression_across_pipeline(self) -> None:
        # PredictionSmoother never promotes NO_SIGN
        smoother = PredictionSmoother(window_size=4, min_consensus=2)
        for _ in range(4):
            self.assertIsNone(smoother.update("NO_SIGN"))

        # SentenceBuilder never appends NO_SIGN / NONE / Uncertain
        builder = SentenceBuilder()
        self.assertFalse(builder.append_word("NO_SIGN"))
        self.assertFalse(builder.append_sign("NO_SIGN"))
        self.assertFalse(builder.append_sign("NONE"))
        self.assertFalse(builder.append_sign("Uncertain"))
        self.assertEqual(builder.text, "")

        # DynamicSignRecognizer marks NO_SIGN with is_confident=False
        dyn = DynamicSignRecognizer(model_path="models/missing_dyn.keras", sequence_length=10, min_sequence_length=2)
        dyn._model = MagicMock()
        dyn.class_labels = ("HELLO", "NO_SIGN", "THANK_YOU")
        dyn._mean = np.zeros(NUM_FEATURES, dtype=np.float32)
        dyn._scale = np.ones(NUM_FEATURES, dtype=np.float32)
        dyn._model.predict.return_value = np.array([[0.05, 0.92, 0.03]])
        for _ in range(3):
            dyn.sequence_buffer.add_frame(np.ones(NUM_FEATURES, dtype=np.float32))
        res = dyn.predict_sequence()
        self.assertEqual(res.label, "NO_SIGN")
        self.assertFalse(res.is_confident)

    def test_duplicate_sign_guard_blocks_hold_and_allows_resign_after_reset(self) -> None:
        guard = DuplicateSignGuard(cooldown_seconds=1.0)
        # First HELLO accepted
        self.assertTrue(guard.should_accept("HELLO", now=1.0))
        # Holding HELLO continuously is blocked even after cooldown
        self.assertFalse(guard.should_accept("HELLO", now=1.2))
        self.assertFalse(guard.should_accept("HELLO", now=2.5))

        # Genuine pause (NO_SIGN / hand drop) clears awaiting_reset
        self.assertFalse(guard.should_accept("NO_SIGN", now=2.6))
        # Within cooldown (2.6 - 1.0 = 1.6 >= 1.0), wait: last accepted was 1.0 -> allowed after reset & cooldown
        self.assertTrue(guard.should_accept("HELLO", now=2.8))

        # Switching to THANK_YOU is accepted immediately
        self.assertTrue(guard.should_accept("THANK_YOU", now=2.9))

    def test_unified_sentence_builder_combines_letters_and_words(self) -> None:
        builder = SentenceBuilder()
        self.assertTrue(builder.append_letter("H"))
        self.assertTrue(builder.append_letter("I"))
        self.assertEqual(builder.text, "HI")

        self.assertTrue(builder.append_word("HELLO"))
        self.assertEqual(builder.text, "HI HELLO")

        self.assertTrue(builder.append_word("THANK_YOU"))
        self.assertEqual(builder.text, "HI HELLO THANK YOU")

        # Letter after a word inserts a space cleanly
        self.assertTrue(builder.append_letter("A"))
        self.assertEqual(builder.text, "HI HELLO THANK YOU A")

        self.assertTrue(builder.undo())
        self.assertEqual(builder.text, "HI HELLO THANK YOU")

        self.assertTrue(builder.backspace())
        self.assertEqual(builder.text, "HI HELLO THANK YO")

        builder.insert_space()
        self.assertTrue(builder.text.endswith(" "))
        builder.clear()
        self.assertEqual(builder.text, "")

    def test_speech_manager_queue_filtering_and_stop(self) -> None:
        spoken: list[str] = []
        stopped = []

        def fake_speak(text: str) -> None:
            spoken.append(text)
            time.sleep(0.02)

        def fake_stop() -> None:
            stopped.append(True)

        speech = SpeechManager(speak_fn=fake_speak, stop_fn=fake_stop)
        try:
            # Ignored tokens are never queued
            self.assertFalse(speech.speak("NO_SIGN"))
            self.assertFalse(speech.speak("Uncertain"))
            self.assertFalse(speech.speak("   "))

            self.assertTrue(speech.speak("HELLO"))
            self.assertTrue(speech.speak("THANK YOU"))
            speech._queue.join()
            self.assertEqual(spoken, ["HELLO", "THANK YOU"])

            # Stop drains queued items and invokes stop_fn
            speech.stop()
            self.assertTrue(len(stopped) >= 1)
        finally:
            speech.shutdown()

    @patch("src.ui.read_frame")
    @patch("src.ui.initialize_camera")
    def test_dynamic_inference_cadence_and_auto_commit_without_duplicates(
        self, mock_init_cam: MagicMock, mock_read_frame: MagicMock
    ) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_init_cam.return_value = mock_cap
        mock_read_frame.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))

        mock_detector = MagicMock()
        mock_detector.detect.return_value = [
            DetectedHand(landmarks=_make_landmarks(0.1), handedness="Right", score=0.95)
        ]

        dyn = MagicMock(spec=DynamicSignRecognizer)
        dyn.is_trained = True
        dyn.sequence_buffer = MagicMock()
        dyn.sequence_buffer.is_ready = True
        dyn.predict_sequence.return_value = PredictionResult(
            label="HELLO",
            raw_label="HELLO",
            score=0.92,
            score_type="probability",
            is_confident=True,
        )

        spoken: list[str] = []
        speech = SpeechManager(speak_fn=lambda t: spoken.append(t))
        try:
            session = RecognitionSession(
                recognizer=MagicMock(),
                detector=mock_detector,
                dynamic_recognizer=dyn,
                dynamic_smoother=PredictionSmoother(window_size=3, min_consensus=2),
                duplicate_guard=DuplicateSignGuard(cooldown_seconds=1.0),
                mode_manager=ModeManager(initial_mode=SignMode.DYNAMIC),
                speech_manager=speech,
                dynamic_inference_interval=0.50,
                auto_speak=True,
            )
            session.start_camera()

            # Simulate 2 frames inside 0.50s cadence window, then 1 frame after 0.50s
            with patch(
                "src.ui.time.perf_counter",
                side_effect=[1.0, 1.001, 1.002, 1.05, 1.60, 1.601, 1.602],
            ):
                s1 = session.process_next_frame()
                s2 = session.process_next_frame()
                s3 = session.process_next_frame()

            # predict_sequence called twice (at t=1.0 and t=1.60), landmarks pushed 3 times
            self.assertEqual(dyn.push_landmarks.call_count, 3)
            self.assertEqual(dyn.predict_sequence.call_count, 2)
            assert s1 is not None and s2 is not None and s3 is not None
            # Cached frame s2 must NOT double-vote in dynamic_smoother
            self.assertIsNone(s2.auto_committed_word)
            self.assertEqual(s3.auto_committed_word, "HELLO")
            self.assertEqual(session.sentence_builder.text, "HELLO")

            # Wait briefly for speech worker
            speech._queue.join()
            self.assertEqual(spoken, ["HELLO"])
        finally:
            session.shutdown()


if __name__ == "__main__":
    unittest.main()
