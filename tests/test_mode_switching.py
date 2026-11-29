"""Unit tests for mode switching, motion detection, sequence buffer, and dynamic recognizer."""

import unittest

import numpy as np

from src.dynamic_sign_recognizer import DynamicSignRecognizer
from src.landmark_features import NUM_FEATURES
from src.mode_manager import ModeManager, SignMode
from src.motion_detector import MotionConfig, MotionDetector
from src.sequence_buffer import SequenceBuffer


def _make_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [(offset + 0.02 * i, 0.01 * i, 0.0) for i in range(21)]


class TestMotionAndModeSwitching(unittest.TestCase):
    """Tests for MotionDetector, ModeManager, SequenceBuffer, and DynamicSignRecognizer."""

    def test_manual_static_and_dynamic_modes_stay_locked(self) -> None:
        manager = ModeManager(initial_mode=SignMode.STATIC)
        self.assertEqual(manager.selected_mode, SignMode.STATIC)
        self.assertEqual(manager.active_mode, SignMode.STATIC)

        # Even large movement must not switch out of manual STATIC
        for step in range(10):
            state = manager.update(_make_landmarks(offset=0.2 * step), timestamp=float(step))
            self.assertEqual(state.selected_mode, SignMode.STATIC)
            self.assertEqual(state.active_mode, SignMode.STATIC)
            self.assertFalse(state.mode_changed)

        # Manual DYNAMIC stays locked even when hand is completely still
        changed = manager.set_mode(SignMode.DYNAMIC)
        self.assertTrue(changed)
        for step in range(10):
            state = manager.update(_make_landmarks(offset=0.0), timestamp=10.0 + step)
            self.assertEqual(state.selected_mode, SignMode.DYNAMIC)
            self.assertEqual(state.active_mode, SignMode.DYNAMIC)
            self.assertFalse(state.mode_changed)

    def test_auto_mode_ignores_small_jitter_and_switches_on_sustained_motion(self) -> None:
        config = MotionConfig(
            window_size=6,
            enter_dynamic_threshold=0.03,
            exit_dynamic_threshold=0.01,
            min_dynamic_frames=3,
            min_static_frames=3,
            cooldown_seconds=0.5,
        )
        manager = ModeManager(initial_mode=SignMode.AUTO, motion_detector=MotionDetector(config))

        # Small natural jitter (0.002 < 0.03) keeps AUTO in STATIC
        for step in range(6):
            jitter = 0.002 if step % 2 == 0 else 0.0
            state = manager.update(_make_landmarks(offset=jitter), timestamp=float(step) * 0.1)
            self.assertEqual(state.active_mode, SignMode.STATIC)

        # Sustained large motion triggers DYNAMIC after min_dynamic_frames
        switch_time = None
        for step in range(6):
            t = 1.0 + step * 0.1
            state = manager.update(_make_landmarks(offset=0.1 * (step + 1)), timestamp=t)
            if state.active_mode == SignMode.DYNAMIC:
                switch_time = t
                break
        self.assertIsNotNone(switch_time)
        assert switch_time is not None

        # Cooldown (0.5s) prevents immediate flip back to STATIC even with still frames
        for i in range(4):
            state_during_cooldown = manager.update(
                _make_landmarks(offset=0.3), timestamp=switch_time + 0.05 * (i + 1)
            )
        self.assertEqual(state_during_cooldown.active_mode, SignMode.DYNAMIC)

        # After cooldown elapses with still frames, returns to STATIC
        for i in range(4):
            state_after = manager.update(
                _make_landmarks(offset=0.3), timestamp=switch_time + 0.6 + 0.1 * i
            )
        self.assertEqual(state_after.active_mode, SignMode.STATIC)

    def test_sequence_buffer_behavior(self) -> None:
        buf = SequenceBuffer(max_frames=5, min_frames=3)
        self.assertEqual(len(buf), 0)
        self.assertFalse(buf.is_ready)

        for i in range(3):
            buf.add_frame(np.full(NUM_FEATURES, float(i), dtype=np.float32))
        self.assertTrue(buf.is_ready)
        self.assertEqual(buf.to_array().shape, (3, NUM_FEATURES))
        self.assertEqual(buf.to_padded_array().shape, (5, NUM_FEATURES))

        # Sliding window caps at max_frames=5
        for i in range(5):
            buf.add_frame(np.full(NUM_FEATURES, float(i + 10), dtype=np.float32))
        self.assertEqual(len(buf), 5)

        buf.clear()
        self.assertEqual(len(buf), 0)
        self.assertFalse(buf.is_ready)

    def test_dynamic_recognizer_untrained_never_fabricates(self) -> None:
        dyn = DynamicSignRecognizer(model_path="models/does_not_exist_dynamic.joblib")
        self.assertFalse(dyn.is_trained)
        dyn.push_landmarks(_make_landmarks())
        result = dyn.predict_sequence()
        self.assertEqual(result.label, "Not Trained")
        self.assertEqual(result.raw_label, "Dynamic model not trained yet")
        self.assertFalse(result.is_confident)


if __name__ == "__main__":
    unittest.main()
