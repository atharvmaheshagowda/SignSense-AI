"""Tkinter-free AI Engine adapter wrapping existing SignSense AI modules."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import List, Optional

import cv2
import numpy as np

from backend.schemas.system import BackendRuntimeSettings
from backend.services.speech_service import SpeechService
from src.dynamic_dataset_collector import DynamicDatasetCollector
from src.dynamic_sign_recognizer import (
    DEFAULT_DYNAMIC_METADATA_PATH,
    DEFAULT_DYNAMIC_MODEL_PATH,
    DynamicSignRecognizer,
    DynamicSignRecognizerError,
)
from src.hand_detector import DEFAULT_MODEL_PATH as HAND_LANDMARKER_PATH
from src.hand_detector import HandDetector, HandDetectorError
from src.mode_manager import ModeManager, SignMode
from src.motion_detector import MotionConfig, MotionDetector
from src.sign_recognizer import (
    DEFAULT_METADATA_PATH as STATIC_METADATA_PATH,
    DEFAULT_MODEL_PATH as STATIC_MODEL_PATH,
    DuplicateSignGuard,
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)


@dataclass(frozen=True)
class EngineFrameOutput:
    """Structured non-UI result of processing one webcam frame."""

    selected_mode: SignMode
    active_pipeline: SignMode
    hand_detected: bool
    handedness: Optional[str]
    landmarks: List[List[float]] = field(default_factory=list)
    inference_ms: float = 0.0
    current_label: Optional[str] = None
    stable_label: Optional[str] = None
    committed_sign: Optional[str] = None
    confidence: Optional[float] = None
    score_type: str = "none"
    status_message: str = "Ready"
    sentence_text: str = ""
    processed_frame_bgr: Optional[np.ndarray] = None


class AIEngine:
    """Thread-safe adapter coordinating existing SignSense AI inference components."""

    def __init__(
        self,
        speech_service: Optional[SpeechService] = None,
        settings: Optional[BackendRuntimeSettings] = None,
        load_models: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.settings = settings or BackendRuntimeSettings()
        self.speech_service = speech_service or SpeechService()
        self.speech_service.set_rate(self.settings.speech_rate)

        self.static_error: Optional[str] = None
        self.dynamic_error: Optional[str] = None
        self.detector_error: Optional[str] = None

        self.static_recognizer: Optional[SignRecognizer] = None
        self.dynamic_recognizer: Optional[DynamicSignRecognizer] = None
        self._hand_detector: Optional[HandDetector] = None

        if load_models:
            self._init_models()

        self.motion_detector = MotionDetector(
            MotionConfig(
                enter_dynamic_threshold=self.settings.motion_enter_threshold,
                exit_dynamic_threshold=self.settings.motion_exit_threshold,
            )
        )
        self.mode_manager = ModeManager(
            initial_mode=SignMode(self.settings.default_mode),
            motion_detector=self.motion_detector,
        )
        self.static_smoother = PredictionSmoother(
            window_size=self.settings.static_smoothing_window,
            min_consensus=min(5, self.settings.static_smoothing_window),
        )
        self.dynamic_smoother = PredictionSmoother(
            window_size=self.settings.dynamic_smoothing_window,
            min_consensus=min(3, self.settings.dynamic_smoothing_window),
        )
        self.duplicate_guard = DuplicateSignGuard(
            cooldown_seconds=self.settings.duplicate_cooldown_seconds
        )
        self.sentence_builder = SentenceBuilder()
        self.dynamic_collector = DynamicDatasetCollector()

        self._last_dynamic_infer_time: float = float("-inf")
        self._last_dynamic_prediction: Optional[PredictionResult] = None

    def _init_models(self) -> None:
        if STATIC_MODEL_PATH.is_file() and STATIC_METADATA_PATH.is_file():
            try:
                self.static_recognizer = SignRecognizer(
                    model_path=STATIC_MODEL_PATH,
                    metadata_path=STATIC_METADATA_PATH,
                    confidence_threshold=self.settings.static_confidence_threshold,
                )
            except SignRecognizerError as exc:
                self.static_error = str(exc)
        else:
            self.static_error = "Static model or metadata file not found."

        try:
            self.dynamic_recognizer = DynamicSignRecognizer(
                model_path=DEFAULT_DYNAMIC_MODEL_PATH,
                metadata_path=DEFAULT_DYNAMIC_METADATA_PATH,
                confidence_threshold=self.settings.dynamic_confidence_threshold,
            )
            if not self.dynamic_recognizer.is_trained:
                self.dynamic_error = "Dynamic model file not found."
        except DynamicSignRecognizerError as exc:
            self.dynamic_error = str(exc)

    def reload_dynamic_model(self) -> bool:
        """Reload dynamic LSTM artifact & metadata cleanly after verified training."""
        with self._lock:
            try:
                reloaded = DynamicSignRecognizer(
                    model_path=DEFAULT_DYNAMIC_MODEL_PATH,
                    metadata_path=DEFAULT_DYNAMIC_METADATA_PATH,
                    confidence_threshold=self.settings.dynamic_confidence_threshold,
                )
                self.dynamic_recognizer = reloaded
                self.dynamic_error = (
                    None if reloaded.is_trained else "Dynamic model file not found."
                )
                self.dynamic_smoother.reset()
                self._last_dynamic_prediction = None
                self._last_dynamic_infer_time = float("-inf")
                return reloaded.is_trained
            except DynamicSignRecognizerError as exc:
                self.dynamic_error = str(exc)
                return False

    def ensure_hand_detector(self) -> HandDetector:
        """Lazily initialize MediaPipe HandDetector when camera capture starts."""
        with self._lock:
            if self._hand_detector is None:
                try:
                    self._hand_detector = HandDetector(max_num_hands=2)
                    self.detector_error = None
                except HandDetectorError as exc:
                    self.detector_error = str(exc)
                    raise
            return self._hand_detector

    @property
    def hand_landmarker_available(self) -> bool:
        return HAND_LANDMARKER_PATH.is_file()

    @property
    def hand_detector_ready(self) -> bool:
        return self._hand_detector is not None

    def apply_settings(self, next_settings: BackendRuntimeSettings) -> BackendRuntimeSettings:
        """Apply updated runtime settings to all live engine components."""
        with self._lock:
            self.settings = next_settings
            if self.static_recognizer is not None:
                self.static_recognizer.confidence_threshold = (
                    next_settings.static_confidence_threshold
                )
            if self.dynamic_recognizer is not None:
                self.dynamic_recognizer.confidence_threshold = (
                    next_settings.dynamic_confidence_threshold
                )
            self.duplicate_guard.cooldown_seconds = (
                next_settings.duplicate_cooldown_seconds
            )
            self.motion_detector.config = MotionConfig(
                window_size=self.motion_detector.config.window_size,
                enter_dynamic_threshold=next_settings.motion_enter_threshold,
                exit_dynamic_threshold=min(
                    next_settings.motion_exit_threshold,
                    next_settings.motion_enter_threshold,
                ),
                min_dynamic_frames=self.motion_detector.config.min_dynamic_frames,
                min_static_frames=self.motion_detector.config.min_static_frames,
                cooldown_seconds=self.motion_detector.config.cooldown_seconds,
            )
            self.static_smoother = PredictionSmoother(
                window_size=next_settings.static_smoothing_window,
                min_consensus=min(
                    max(1, next_settings.static_smoothing_window // 2 + 1),
                    next_settings.static_smoothing_window,
                ),
            )
            self.dynamic_smoother = PredictionSmoother(
                window_size=next_settings.dynamic_smoothing_window,
                min_consensus=min(
                    max(1, next_settings.dynamic_smoothing_window // 2 + 1),
                    next_settings.dynamic_smoothing_window,
                ),
            )
            self.speech_service.set_rate(next_settings.speech_rate)
            return self.settings

    def set_mode(self, mode: SignMode | str) -> SignMode:
        """Switch mode and clear incompatible static/dynamic prediction buffers."""
        with self._lock:
            self.mode_manager.set_mode(mode)
            self.static_smoother.reset()
            self.dynamic_smoother.reset()
            self.duplicate_guard.notify_reset()
            if self.dynamic_recognizer is not None:
                self.dynamic_recognizer.reset()
            self._last_dynamic_prediction = None
            self._last_dynamic_infer_time = float("-inf")
            return self.mode_manager.selected_mode

    def reset_transient_state(self) -> None:
        """Clear transient smoothing/sequence state on camera start or stop."""
        with self._lock:
            self.static_smoother.reset()
            self.dynamic_smoother.reset()
            self.duplicate_guard.clear()
            if self.dynamic_recognizer is not None:
                self.dynamic_recognizer.reset()
            self._last_dynamic_prediction = None
            self._last_dynamic_infer_time = float("-inf")

    def sentence_add(self, sign: Optional[str]) -> str:
        """Append a valid stabilized sign to SentenceBuilder."""
        with self._lock:
            if self.sentence_builder.append_sign(sign) and self.settings.auto_speak:
                self.speech_service.speak(sign)
            return self.sentence_builder.text

    def sentence_backspace(self) -> str:
        with self._lock:
            self.sentence_builder.backspace()
            return self.sentence_builder.text

    def sentence_undo(self) -> str:
        with self._lock:
            self.sentence_builder.undo()
            return self.sentence_builder.text

    def sentence_space(self) -> str:
        with self._lock:
            self.sentence_builder.insert_space()
            return self.sentence_builder.text

    def sentence_clear(self) -> str:
        with self._lock:
            self.sentence_builder.clear()
            return self.sentence_builder.text

    def process_frame(
        self, frame_bgr: np.ndarray, now: Optional[float] = None
    ) -> EngineFrameOutput:
        """Run detection, mode routing, inference, and stabilization on one frame."""
        detector = self.ensure_hand_detector()
        current_time = time.perf_counter() if now is None else float(now)

        if self.settings.mirror_camera:
            frame_bgr = cv2.flip(frame_bgr, 1)

        hands = detector.detect(frame_bgr, timestamp_ms=int(current_time * 1000))

        landmarks_xy: List[List[float]] = []
        if hands:
            for lm in hands[0].landmarks:
                if hasattr(lm, "x") and hasattr(lm, "y"):
                    landmarks_xy.append([round(float(lm.x), 4), round(float(lm.y), 4)])
                elif isinstance(lm, (tuple, list, np.ndarray)) and len(lm) >= 2:
                    landmarks_xy.append([round(float(lm[0]), 4), round(float(lm[1]), 4)])

        with self._lock:
            prediction: Optional[PredictionResult] = None
            stable_label: Optional[str] = None
            committed_sign: Optional[str] = None
            inference_ms = 0.0

            if hands:
                mode_state = self.mode_manager.update(
                    hands[0].landmarks, timestamp=current_time
                )
                if mode_state.mode_changed:
                    if mode_state.active_mode == SignMode.DYNAMIC:
                        self.static_smoother.reset()
                        self._last_dynamic_prediction = None
                        self._last_dynamic_infer_time = float("-inf")
                    else:
                        self.dynamic_smoother.reset()
                        if self.dynamic_recognizer is not None:
                            self.dynamic_recognizer.reset()
                        self._last_dynamic_prediction = None

                if mode_state.active_mode == SignMode.STATIC:
                    if self.static_recognizer is not None:
                        t0 = time.perf_counter()
                        prediction = self.static_recognizer.predict_landmarks(
                            hands[0].landmarks
                        )
                        inference_ms = (time.perf_counter() - t0) * 1000.0
                        stable_label = self.static_smoother.update(prediction.label)
                else:
                    if self.dynamic_recognizer is not None:
                        self.dynamic_recognizer.push_landmarks(hands[0].landmarks)
                        should_infer = (
                            self._last_dynamic_prediction is None
                            or not self.dynamic_recognizer.sequence_buffer.is_ready
                            or (current_time - self._last_dynamic_infer_time)
                            >= self.settings.dynamic_inference_interval_seconds
                        )
                        if should_infer:
                            t0 = time.perf_counter()
                            prediction = self.dynamic_recognizer.predict_sequence()
                            inference_ms = (time.perf_counter() - t0) * 1000.0
                            self._last_dynamic_prediction = prediction
                            self._last_dynamic_infer_time = current_time

                            if prediction.label in (
                                "NO_SIGN",
                                "Uncertain",
                                "Collecting...",
                                "Not Trained",
                            ):
                                if prediction.label == "NO_SIGN":
                                    self.duplicate_guard.notify_reset()
                                stable_label = self.dynamic_smoother.update(
                                    prediction.label
                                )
                            else:
                                stable_label = self.dynamic_smoother.update(
                                    prediction.label
                                )
                                if (
                                    stable_label is not None
                                    and self.duplicate_guard.should_accept(
                                        stable_label, now=current_time
                                    )
                                ):
                                    if self.sentence_builder.append_word(stable_label):
                                        committed_sign = stable_label
                                        if self.settings.auto_speak:
                                            self.speech_service.speak(stable_label)
                        else:
                            prediction = self._last_dynamic_prediction
                            stable_label = self.dynamic_smoother.stable_label
            else:
                mode_state = self.mode_manager.update(None, timestamp=current_time)
                stable_label = self.static_smoother.update(None)
                self.dynamic_smoother.update(None)
                self.duplicate_guard.notify_reset()
                if self.dynamic_recognizer is not None:
                    self.dynamic_recognizer.reset()
                self._last_dynamic_prediction = None

            if not hands:
                status_message = "No hand detected"
            elif mode_state.active_mode == SignMode.DYNAMIC and (
                self.dynamic_recognizer is None or not self.dynamic_recognizer.is_trained
            ):
                status_message = "Dynamic model not trained yet"
            elif mode_state.active_mode == SignMode.STATIC and self.static_recognizer is None:
                status_message = "Static model unavailable"
            elif prediction is None:
                status_message = "Waiting"
            elif prediction.label == "NO_SIGN":
                status_message = "No active sign"
            elif prediction.label == "Uncertain":
                status_message = "Uncertain"
            elif prediction.label == "Collecting...":
                status_message = "Collecting sequence..."
            elif stable_label is not None:
                status_message = "Stabilized"
            else:
                status_message = "Stabilizing..."

            raw_handedness = hands[0].handedness if hands else None
            handedness_str = (
                raw_handedness if isinstance(raw_handedness, str) else None
            )

            return EngineFrameOutput(
                selected_mode=mode_state.selected_mode,
                active_pipeline=mode_state.active_mode,
                hand_detected=bool(hands),
                handedness=handedness_str,
                landmarks=landmarks_xy,
                inference_ms=inference_ms,
                current_label=prediction.label if prediction is not None else None,
                stable_label=stable_label,
                committed_sign=committed_sign,
                confidence=prediction.score if prediction is not None else None,
                score_type=prediction.score_type if prediction is not None else "none",
                status_message=status_message,
                sentence_text=self.sentence_builder.text,
                processed_frame_bgr=frame_bgr,
            )

    def shutdown(self) -> None:
        """Close MediaPipe detector and speech resources safely."""
        with self._lock:
            if self._hand_detector is not None:
                self._hand_detector.close()
                self._hand_detector = None
            self.speech_service.shutdown()
