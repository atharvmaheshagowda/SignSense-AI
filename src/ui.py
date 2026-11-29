"""Polished Tkinter desktop UI and controller for SignSense AI."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Deque, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.dynamic_dataset_collector import (
    DEFAULT_DYNAMIC_LABELS,
    DynamicDatasetCollector,
    DynamicDatasetError,
)
from src.dynamic_sign_recognizer import DynamicSignRecognizer, DynamicSignRecognizerError
from src.hand_detector import DetectedHand, HandDetector, HandDetectorError
from src.mode_manager import ModeManager, SignMode
from src.sign_recognizer import (
    DuplicateSignGuard,
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)
from src.speech import SpeechManager


@dataclass(frozen=True)
class FrameState:
    """Snapshot of a single processed webcam frame for UI rendering."""

    frame_bgr: np.ndarray
    fps: float
    hands: Sequence[DetectedHand]
    prediction: Optional[PredictionResult]
    stable_label: Optional[str]
    hand_status: str
    prediction_status: str
    confidence_text: str
    selected_mode: str = "AUTO"
    active_mode: str = "STATIC"
    is_recording: bool = False
    recording_label: str = ""
    recording_frames: int = 0
    recording_duration: float = 0.0
    recording_message: str = ""
    recording_saved_path: Optional[str] = None
    recording_error: bool = False
    inference_ms: float = 0.0
    auto_committed_word: Optional[str] = None


class RecognitionSession:
    """UI-independent controller coordinating camera, detector, recognizer, and buffer."""

    def __init__(
        self,
        recognizer: Optional[SignRecognizer] = None,
        detector: Optional[HandDetector] = None,
        smoother: Optional[PredictionSmoother] = None,
        dynamic_smoother: Optional[PredictionSmoother] = None,
        duplicate_guard: Optional[DuplicateSignGuard] = None,
        sentence_builder: Optional[SentenceBuilder] = None,
        dynamic_recognizer: Optional[DynamicSignRecognizer] = None,
        mode_manager: Optional[ModeManager] = None,
        dynamic_collector: Optional[DynamicDatasetCollector] = None,
        speech_manager: Optional[SpeechManager] = None,
        dynamic_inference_interval: float = 0.20,
        auto_speak: bool = False,
        camera_index: int = 0,
    ) -> None:
        self.camera_index = camera_index
        self.recognizer = recognizer or SignRecognizer()
        self._detector = detector
        self.smoother = smoother or PredictionSmoother(window_size=8, min_consensus=5)
        self.dynamic_smoother = dynamic_smoother or PredictionSmoother(
            window_size=5, min_consensus=3
        )
        self.duplicate_guard = duplicate_guard or DuplicateSignGuard(cooldown_seconds=1.5)
        self.sentence_builder = sentence_builder or SentenceBuilder()
        self.dynamic_recognizer = dynamic_recognizer or DynamicSignRecognizer()
        self.mode_manager = mode_manager or ModeManager()
        self.dynamic_collector = dynamic_collector or DynamicDatasetCollector()
        self.speech_manager = speech_manager or SpeechManager()

        self.dynamic_inference_interval = max(0.0, float(dynamic_inference_interval))
        self.auto_speak = bool(auto_speak)

        self._cap: Optional[cv2.VideoCapture] = None
        self._prev_time: Optional[float] = None
        self._fps: float = 0.0
        self._last_dynamic_infer_time: float = float("-inf")
        self._last_dynamic_prediction: Optional[PredictionResult] = None
        self._static_latencies_ms: Deque[float] = deque(maxlen=30)
        self._dynamic_latencies_ms: Deque[float] = deque(maxlen=30)

    @property
    def is_running(self) -> bool:
        """Return True if the webcam is currently active."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def average_static_latency_ms(self) -> float:
        if not self._static_latencies_ms:
            return 0.0
        return float(sum(self._static_latencies_ms) / len(self._static_latencies_ms))

    @property
    def average_dynamic_latency_ms(self) -> float:
        if not self._dynamic_latencies_ms:
            return 0.0
        return float(sum(self._dynamic_latencies_ms) / len(self._dynamic_latencies_ms))

    def set_mode(self, mode: SignMode | str) -> None:
        """Switch recognition mode and clear incompatible prediction/sequence buffers."""
        self.mode_manager.set_mode(mode)
        self.smoother.reset()
        self.dynamic_smoother.reset()
        self.duplicate_guard.notify_reset()
        self.dynamic_recognizer.reset()
        self._last_dynamic_prediction = None
        self._last_dynamic_infer_time = float("-inf")

    def start_camera(self) -> None:
        """Initialize detector (if needed) and open the webcam once."""
        if self.is_running:
            return

        if self._detector is None:
            self._detector = HandDetector(max_num_hands=2)

        self._cap = initialize_camera(camera_index=self.camera_index)
        self._prev_time = time.perf_counter()
        self._fps = 0.0
        self.smoother.reset()
        self.dynamic_smoother.reset()
        self.duplicate_guard.clear()
        self.dynamic_recognizer.reset()
        self._last_dynamic_prediction = None
        self._last_dynamic_infer_time = float("-inf")

    def stop_camera(self) -> None:
        """Stop the webcam and reset transient prediction state."""
        if self.dynamic_collector.is_recording:
            self.dynamic_collector.cancel_recording()
        release_camera(self._cap)
        self._cap = None
        self._prev_time = None
        self._fps = 0.0
        self.smoother.reset()
        self.dynamic_smoother.reset()
        self.duplicate_guard.clear()
        self.dynamic_recognizer.reset()
        self._last_dynamic_prediction = None
        self._last_dynamic_infer_time = float("-inf")

    def start_dynamic_recording(self, label: str) -> str:
        """Start recording a dynamic sign sample if the camera is active."""
        if not self.is_running:
            raise DynamicDatasetError("Start the camera before recording a dynamic sample.")
        self.smoother.reset()
        self.dynamic_smoother.reset()
        self.dynamic_recognizer.reset()
        self._last_dynamic_prediction = None
        return self.dynamic_collector.start_recording(label)

    def stop_dynamic_recording(self) -> str:
        """Stop and save the active dynamic sign sample, returning the saved path."""
        saved_path = self.dynamic_collector.stop_and_save()
        return str(saved_path)

    def shutdown(self) -> None:
        """Release camera, speech synthesizer, and MediaPipe detector safely."""
        self.stop_camera()
        self.speech_manager.shutdown()
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def process_next_frame(self) -> Optional[FrameState]:
        """Capture one frame, route through active mode pipeline, and return FrameState."""
        if not self.is_running or self._detector is None:
            return None

        success, frame = read_frame(self._cap)
        if not success or frame is None:
            raise CameraError("Failed to read frame from webcam.")

        frame = cv2.flip(frame, 1)

        now = time.perf_counter()
        if self._prev_time is not None:
            elapsed = now - self._prev_time
            if elapsed > 0:
                self._fps = 1.0 / elapsed
        self._prev_time = now

        hands = self._detector.detect(frame, timestamp_ms=int(now * 1000))
        self._detector.draw_landmarks(frame, hands)

        prediction: Optional[PredictionResult] = None
        stable_label: Optional[str] = None
        hand_status = (
            f"Hand detected ({hands[0].handedness})" if hands else "No hand detected"
        )

        if self.dynamic_collector.is_recording:
            rec_label = self.dynamic_collector.active_label
            landmarks = hands[0].landmarks if hands else None
            _, should_stop, warn = self.dynamic_collector.record_landmarks(
                landmarks, now=now
            )
            rec_frames = self.dynamic_collector.frame_count
            rec_elapsed = self.dynamic_collector.get_elapsed_seconds(now=now)
            saved_path: Optional[str] = None
            rec_error = False
            rec_msg = warn or f"Recording '{rec_label}'..."

            if should_stop:
                try:
                    saved_path = str(self.dynamic_collector.stop_and_save())
                    count = self.dynamic_collector.get_label_count(rec_label)
                    rec_msg = f"Saved '{rec_label}' sample #{count}"
                except DynamicDatasetError as exc:
                    rec_msg = str(exc)
                    rec_error = True

            return FrameState(
                frame_bgr=frame,
                fps=self._fps,
                hands=hands,
                prediction=None,
                stable_label=None,
                hand_status=hand_status,
                prediction_status="Paused (Recording dynamic sample)",
                confidence_text="-",
                selected_mode=self.mode_manager.selected_mode.value,
                active_mode=self.mode_manager.active_mode.value,
                is_recording=self.dynamic_collector.is_recording,
                recording_label=rec_label,
                recording_frames=rec_frames,
                recording_duration=rec_elapsed,
                recording_message=rec_msg,
                recording_saved_path=saved_path,
                recording_error=rec_error,
            )

        inference_ms = 0.0
        auto_committed_word: Optional[str] = None

        if hands:
            mode_state = self.mode_manager.update(hands[0].landmarks, timestamp=now)
            if mode_state.mode_changed:
                if mode_state.active_mode == SignMode.DYNAMIC:
                    self.smoother.reset()
                    self._last_dynamic_prediction = None
                    self._last_dynamic_infer_time = float("-inf")
                else:
                    self.dynamic_smoother.reset()
                    self.dynamic_recognizer.reset()
                    self._last_dynamic_prediction = None

            if mode_state.active_mode == SignMode.STATIC:
                try:
                    t_inf0 = time.perf_counter()
                    prediction = self.recognizer.predict_landmarks(hands[0].landmarks)
                    inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                    self._static_latencies_ms.append(inference_ms)
                    stable_label = self.smoother.update(prediction.label)
                except SignRecognizerError:
                    stable_label = self.smoother.update(None)
            else:
                try:
                    self.dynamic_recognizer.push_landmarks(hands[0].landmarks)
                    should_run_infer = (
                        self._last_dynamic_prediction is None
                        or not self.dynamic_recognizer.sequence_buffer.is_ready
                        or (now - self._last_dynamic_infer_time) >= self.dynamic_inference_interval
                    )
                    if should_run_infer:
                        t_inf0 = time.perf_counter()
                        prediction = self.dynamic_recognizer.predict_sequence()
                        inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                        if self.dynamic_recognizer.is_trained and self.dynamic_recognizer.sequence_buffer.is_ready:
                            self._dynamic_latencies_ms.append(inference_ms)
                        self._last_dynamic_prediction = prediction
                        self._last_dynamic_infer_time = now

                        if prediction.label in ("NO_SIGN", "Uncertain", "Collecting...", "Not Trained"):
                            if prediction.label == "NO_SIGN":
                                self.duplicate_guard.notify_reset()
                            stable_label = self.dynamic_smoother.update(prediction.label)
                        else:
                            stable_label = self.dynamic_smoother.update(prediction.label)
                            if (
                                stable_label is not None
                                and self.duplicate_guard.should_accept(stable_label, now=now)
                            ):
                                if self.sentence_builder.append_word(stable_label):
                                    auto_committed_word = stable_label
                                    if self.auto_speak:
                                        self.speech_manager.speak(stable_label)
                    else:
                        prediction = self._last_dynamic_prediction
                        stable_label = self.dynamic_smoother.stable_label
                except DynamicSignRecognizerError:
                    prediction = None
                    stable_label = None
        else:
            mode_state = self.mode_manager.update(None, timestamp=now)
            stable_label = self.smoother.update(None)
            self.dynamic_smoother.update(None)
            self.duplicate_guard.notify_reset()
            self.dynamic_recognizer.reset()
            self._last_dynamic_prediction = None

        hand_status = (
            f"Hand detected ({hands[0].handedness})" if hands else "No hand detected"
        )
        if not hands:
            prediction_status = "No hand detected"
            confidence_text = "-"
        elif mode_state.active_mode == SignMode.DYNAMIC and not self.dynamic_recognizer.is_trained:
            prediction_status = "Dynamic model not trained yet"
            confidence_text = "-"
        elif prediction is None:
            prediction_status = "Waiting"
            confidence_text = "-"
        elif prediction.label == "NO_SIGN":
            prediction_status = "Ready (No active sign)"
            confidence_text = "-"
        elif prediction.label == "Uncertain":
            prediction_status = "Uncertain"
            confidence_text = self._format_confidence(prediction)
        elif prediction.label == "Collecting...":
            prediction_status = "Collecting sequence..."
            confidence_text = "-"
        elif stable_label is not None:
            prediction_status = "Stable"
            confidence_text = self._format_confidence(prediction)
        else:
            prediction_status = "Stabilizing..."
            confidence_text = self._format_confidence(prediction)

        return FrameState(
            frame_bgr=frame,
            fps=self._fps,
            hands=hands,
            prediction=prediction,
            stable_label=stable_label,
            hand_status=hand_status,
            prediction_status=prediction_status,
            confidence_text=confidence_text,
            selected_mode=mode_state.selected_mode.value,
            active_mode=mode_state.active_mode.value,
            inference_ms=inference_ms,
            auto_committed_word=auto_committed_word,
        )

    @staticmethod
    def _format_confidence(prediction: PredictionResult) -> str:
        if prediction.score is None:
            return "-"
        if prediction.score_type == "probability":
            return f"{prediction.score * 100.0:.1f}%"
        if prediction.score_type == "decision_score":
            return f"Score: {prediction.score:.2f}"
        return "-"


# Dark theme palette with restrained blue accent
BG_ROOT = "#0F172A"
BG_CARD = "#1E293B"
BG_SURFACE = "#0B1220"
BORDER_SUBTLE = "#334155"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
ACCENT_BLUE = "#3B82F6"
ACCENT_BLUE_HOVER = "#2563EB"
SUCCESS_GREEN = "#22C55E"
WARN_AMBER = "#F59E0B"
DANGER_RED = "#EF4444"


class SignSenseApp:
    """Tkinter desktop interface for SignSense AI."""

    FRAME_INTERVAL_MS = 15

    def __init__(
        self,
        root: tk.Tk,
        session: Optional[RecognitionSession] = None,
    ) -> None:
        self.root = root
        self.root.title("SignSense AI — Offline Sign Language Detector")
        self.root.geometry("1120x740")
        self.root.minsize(920, 620)
        self.root.configure(bg=BG_ROOT)

        self._after_id: Optional[str] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._latest_stable: Optional[str] = None
        self._startup_error: Optional[str] = None
        self._state_lock = threading.Lock()
        self._worker_stop = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._latest_state: Optional[FrameState] = None
        self._worker_error: Optional[str] = None
        self._text_dirty: bool = False

        if session is not None:
            self.session: Optional[RecognitionSession] = session
        else:
            try:
                self.session = RecognitionSession()
            except (SignRecognizerError, HandDetectorError) as exc:
                self.session = None
                self._startup_error = str(exc)

        self._build_ui()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        if self._startup_error:
            self._set_error_state(self._startup_error)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(1, weight=1)

        # Header bar
        header = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(14, 10))
        header.columnconfigure(1, weight=1)

        logo = tk.Label(
            header,
            text="SS",
            bg=ACCENT_BLUE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 14, "bold"),
            width=3,
            pady=6,
        )
        logo.grid(row=0, column=0, padx=(14, 12), pady=10)

        title_box = tk.Frame(header, bg=BG_CARD)
        title_box.grid(row=0, column=1, sticky="w", pady=8)
        tk.Label(
            title_box,
            text="SignSense AI",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="100% Offline Real-Time ASL Recognition  ·  Local CPU",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        metrics_box = tk.Frame(header, bg=BG_CARD)
        metrics_box.grid(row=0, column=2, padx=16, pady=8, sticky="e")

        self.fps_label = tk.Label(
            metrics_box,
            text="FPS: 0.0",
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            font=("Consolas", 10, "bold"),
            padx=10,
            pady=5,
        )
        self.fps_label.pack(side="left", padx=(0, 8))

        self.latency_label = tk.Label(
            metrics_box,
            text="Infer: 0.0 ms",
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            font=("Consolas", 10, "bold"),
            padx=10,
            pady=5,
        )
        self.latency_label.pack(side="left", padx=(0, 8))

        self.camera_badge = tk.Label(
            metrics_box,
            text="CAMERA OFF",
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
        )
        self.camera_badge.pack(side="left")

        # Left column: Camera preview + controls
        left_card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        left_card.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 14))
        left_card.rowconfigure(1, weight=1)
        left_card.columnconfigure(0, weight=1)

        left_top = tk.Frame(left_card, bg=BG_CARD)
        left_top.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 8))
        left_top.columnconfigure(0, weight=1)

        tk.Label(
            left_top,
            text="LIVE CAMERA FEED",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.hand_status_label = tk.Label(
            left_top,
            text="No hand detected",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10, "bold"),
        )
        self.hand_status_label.grid(row=0, column=1, sticky="e")

        self.preview_container = tk.Frame(left_card, bg=BG_SURFACE)
        self.preview_container.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 12))
        self.preview_container.rowconfigure(0, weight=1)
        self.preview_container.columnconfigure(0, weight=1)

        self.preview_label = tk.Label(
            self.preview_container,
            text="Camera is stopped.\nClick 'Start Camera' to begin.",
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            font=("Segoe UI", 12),
            justify="center",
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        cam_controls = tk.Frame(left_card, bg=BG_CARD)
        cam_controls.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))

        self.start_btn = tk.Button(
            cam_controls,
            text="Start Camera",
            command=self.handle_start_camera,
            bg=ACCENT_BLUE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=8,
            cursor="hand2",
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = tk.Button(
            cam_controls,
            text="Stop Camera",
            command=self.handle_stop_camera,
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            activebackground=BORDER_SUBTLE,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=8,
            state="disabled",
            cursor="hand2",
        )
        self.stop_btn.pack(side="left")

        # Right column: Mode Selector + Prediction + Text Builder + Shortcuts
        right_col = tk.Frame(self.root, bg=BG_ROOT)
        right_col.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 14))
        right_col.columnconfigure(0, weight=1)
        right_col.rowconfigure(2, weight=1)

        # Mode selector card
        mode_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        mode_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        mode_card.columnconfigure(0, weight=1)

        mode_top = tk.Frame(mode_card, bg=BG_CARD)
        mode_top.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 6))
        mode_top.columnconfigure(0, weight=1)

        tk.Label(
            mode_top,
            text="RECOGNITION MODE",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.mode_status_label = tk.Label(
            mode_top,
            text="Selected: AUTO  |  Active: STATIC",
            bg=BG_CARD,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
        )
        self.mode_status_label.grid(row=0, column=1, sticky="e")

        mode_btns = tk.Frame(mode_card, bg=BG_CARD)
        mode_btns.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))
        for col in range(3):
            mode_btns.columnconfigure(col, weight=1)

        self.mode_buttons: dict[SignMode, tk.Button] = {}
        for col, (mode_val, label) in enumerate(
            ((SignMode.AUTO, "Auto"), (SignMode.STATIC, "Static"), (SignMode.DYNAMIC, "Dynamic"))
        ):
            btn = tk.Button(
                mode_btns,
                text=label,
                command=lambda m=mode_val: self.handle_set_mode(m),
                bg=ACCENT_BLUE if mode_val == SignMode.AUTO else BG_SURFACE,
                fg=TEXT_PRIMARY,
                activebackground=ACCENT_BLUE_HOVER,
                activeforeground=TEXT_PRIMARY,
                relief="flat",
                font=("Segoe UI", 9, "bold"),
                pady=6,
                cursor="hand2",
            )
            btn.grid(row=0, column=col, sticky="ew", padx=3)
            self.mode_buttons[mode_val] = btn

        # Prediction card
        pred_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        pred_card.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        pred_card.columnconfigure(0, weight=1)

        tk.Label(
            pred_card,
            text="SIGN PREDICTION",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))

        self.predicted_letter_label = tk.Label(
            pred_card,
            text="-",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 52, "bold"),
        )
        self.predicted_letter_label.grid(row=1, column=0, pady=(2, 4))

        info_grid = tk.Frame(pred_card, bg=BG_CARD)
        info_grid.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 14))
        info_grid.columnconfigure(0, weight=1)
        info_grid.columnconfigure(1, weight=1)

        self.stable_label_widget = tk.Label(
            info_grid,
            text="Stable: -",
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            pady=6,
        )
        self.stable_label_widget.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.confidence_label = tk.Label(
            info_grid,
            text="Confidence: -",
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            pady=6,
        )
        self.confidence_label.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.pred_status_label = tk.Label(
            pred_card,
            text="Status: Ready",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10),
        )
        self.pred_status_label.grid(row=3, column=0, sticky="w", padx=14, pady=(0, 12))

        # Recognized text card
        text_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        text_card.grid(row=2, column=0, sticky="nsew", pady=(0, 10))
        text_card.columnconfigure(0, weight=1)
        text_card.rowconfigure(1, weight=1)

        tk.Label(
            text_card,
            text="RECOGNIZED TEXT",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 6))

        self.text_box = tk.Text(
            text_card,
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            font=("Consolas", 14),
            wrap="word",
            relief="flat",
            padx=10,
            pady=10,
            height=4,
            state="disabled",
        )
        self.text_box.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 10))

        text_btns = tk.Frame(text_card, bg=BG_CARD)
        text_btns.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 6))
        for col in range(5):
            text_btns.columnconfigure(col, weight=1)

        self._make_action_btn(text_btns, "Add", self.handle_add_letter, 0, primary=True)
        self._make_action_btn(text_btns, "Backspace", self.handle_backspace, 1)
        self._make_action_btn(text_btns, "Undo", self.handle_undo, 2)
        self._make_action_btn(text_btns, "Space", self.handle_insert_space, 3)
        self._make_action_btn(text_btns, "Clear", self.handle_clear_text, 4)

        speech_row = tk.Frame(text_card, bg=BG_CARD)
        speech_row.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 10))
        speech_row.columnconfigure(0, weight=1)
        speech_row.columnconfigure(1, weight=1)

        self._make_action_btn(speech_row, "Speak Text", self.handle_speak_text, 0, primary=True)
        self._make_action_btn(speech_row, "Stop Speech", self.handle_stop_speech, 1)

        self.auto_speak_var = tk.BooleanVar(
            value=self.session.auto_speak if self.session else False
        )
        self.auto_speak_chk = tk.Checkbutton(
            speech_row,
            text="Auto-Speak",
            variable=self.auto_speak_var,
            command=self.handle_toggle_auto_speak,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            selectcolor=BG_SURFACE,
            activebackground=BG_CARD,
            activeforeground=TEXT_PRIMARY,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.auto_speak_chk.grid(row=0, column=2, padx=(8, 0))

        # Dynamic dataset collection card
        collect_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        collect_card.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        collect_card.columnconfigure(0, weight=1)

        collect_top = tk.Frame(collect_card, bg=BG_CARD)
        collect_top.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 6))
        collect_top.columnconfigure(0, weight=1)

        tk.Label(
            collect_top,
            text="DYNAMIC DATASET COLLECTION",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.rec_saved_count_label = tk.Label(
            collect_top,
            text="Saved: 0",
            bg=BG_CARD,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
        )
        self.rec_saved_count_label.grid(row=0, column=1, sticky="e")

        collect_row = tk.Frame(collect_card, bg=BG_CARD)
        collect_row.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 6))
        collect_row.columnconfigure(0, weight=1)

        self.dynamic_label_var = tk.StringVar(value=DEFAULT_DYNAMIC_LABELS[1])
        self.dynamic_label_combo = ttk.Combobox(
            collect_row,
            textvariable=self.dynamic_label_var,
            values=list(DEFAULT_DYNAMIC_LABELS),
            font=("Segoe UI", 10),
        )
        self.dynamic_label_combo.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.dynamic_label_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_dynamic_label_count())
        self.dynamic_label_combo.bind("<KeyRelease>", lambda _e: self._refresh_dynamic_label_count())

        self.rec_start_btn = tk.Button(
            collect_row,
            text="Start Rec",
            command=self.handle_start_recording,
            bg=ACCENT_BLUE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self.rec_start_btn.grid(row=0, column=1, padx=(0, 4))

        self.rec_stop_btn = tk.Button(
            collect_row,
            text="Stop & Save",
            command=self.handle_stop_recording,
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            activebackground=BORDER_SUBTLE,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
            state="disabled",
            cursor="hand2",
        )
        self.rec_stop_btn.grid(row=0, column=2)

        self.rec_progress_label = tk.Label(
            collect_card,
            text="0.0s / 2.5s  |  0 frames",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Consolas", 9),
        )
        self.rec_progress_label.grid(row=2, column=0, sticky="w", padx=14, pady=(0, 2))

        self.rec_status_label = tk.Label(
            collect_card,
            text="Ready to record dynamic sequence",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        )
        self.rec_status_label.grid(row=3, column=0, sticky="w", padx=14, pady=(0, 10))
        self._refresh_dynamic_label_count()

        # Keyboard shortcuts card
        help_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        help_card.grid(row=4, column=0, sticky="ew")

        tk.Label(
            help_card,
            text="KEYBOARD SHORTCUTS",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=14, pady=(10, 4))

        tk.Label(
            help_card,
            text=(
                "SPACE: Add stable letter   |   BACKSPACE: Delete\n"
                "ENTER: Insert space        |   C: Clear   |   Q / ESC: Exit"
            ),
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Consolas", 9),
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 10))

    def _make_action_btn(
        self,
        parent: tk.Frame,
        text: str,
        command: object,
        column: int,
        primary: bool = False,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=ACCENT_BLUE if primary else BG_SURFACE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_BLUE_HOVER if primary else BORDER_SUBTLE,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=7,
            cursor="hand2",
        )
        btn.grid(row=0, column=column, sticky="ew", padx=3)
        return btn

    def _bind_shortcuts(self) -> None:
        def _guard(fn: object):
            def _handler(event: tk.Event) -> None:
                if isinstance(event.widget, (tk.Entry, ttk.Combobox)):
                    return
                fn()  # type: ignore[operator]
            return _handler

        self.root.bind("<space>", _guard(self.handle_add_letter))
        self.root.bind("<BackSpace>", _guard(self.handle_backspace))
        self.root.bind("<Return>", _guard(self.handle_insert_space))
        self.root.bind("<KeyPress-c>", _guard(self.handle_clear_text))
        self.root.bind("<KeyPress-C>", _guard(self.handle_clear_text))
        self.root.bind("<KeyPress-q>", _guard(self.on_close))
        self.root.bind("<KeyPress-Q>", _guard(self.on_close))
        self.root.bind("<Escape>", lambda _e: self.on_close())

    def _set_error_state(self, message: str) -> None:
        self.camera_badge.config(text="ERROR", fg=DANGER_RED)
        self.pred_status_label.config(text=f"Error: {message}", fg=DANGER_RED)
        self.start_btn.config(state="disabled")
        messagebox.showerror("SignSense AI Error", message)

    def handle_set_mode(self, mode: SignMode) -> None:
        if self.session is None:
            return
        self.session.set_mode(mode)
        self._latest_stable = None
        for mode_key, btn in self.mode_buttons.items():
            btn.config(bg=ACCENT_BLUE if mode_key == mode else BG_SURFACE)

        selected = self.session.mode_manager.selected_mode.value
        active = self.session.mode_manager.active_mode.value
        self.mode_status_label.config(text=f"Selected: {selected}  |  Active: {active}")

        if active == SignMode.DYNAMIC.value and not self.session.dynamic_recognizer.is_trained:
            self.predicted_letter_label.config(text="-", fg=TEXT_MUTED, font=("Segoe UI", 52, "bold"))
            self.pred_status_label.config(text="Status: Dynamic model not trained yet", fg=WARN_AMBER)
        else:
            self.predicted_letter_label.config(text="-", fg=TEXT_PRIMARY, font=("Segoe UI", 52, "bold"))
            self.pred_status_label.config(text="Status: Ready", fg=TEXT_MUTED)
        self.stable_label_widget.config(text="Stable: -")
        self.confidence_label.config(text="Confidence: -")

    def handle_start_camera(self) -> None:
        if self.session is None or self.session.is_running:
            return
        try:
            self.session.start_camera()
        except (CameraError, HandDetectorError) as exc:
            messagebox.showerror("Camera Error", str(exc))
            self.pred_status_label.config(text=f"Error: {exc}", fg=DANGER_RED)
            return

        with self._state_lock:
            self._latest_state = None
            self._worker_error = None
            self._text_dirty = False
        self._worker_stop.clear()
        self._worker_thread = threading.Thread(
            target=self._capture_worker, name="SignSenseInferenceWorker", daemon=True
        )
        self._worker_thread.start()

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.camera_badge.config(text="LIVE", fg=SUCCESS_GREEN)
        self._schedule_next_frame()

    def handle_stop_camera(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

        self._worker_stop.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None

        if self.session is not None:
            self.session.stop_camera()

        with self._state_lock:
            self._latest_state = None
            self._worker_error = None
            self._text_dirty = False

        self._latest_stable = None
        self._photo_image = None
        self.preview_label.config(
            image="",
            text="Camera is stopped.\nClick 'Start Camera' to begin.",
        )
        self.fps_label.config(text="FPS: 0.0", fg=TEXT_MUTED)
        self.latency_label.config(text="Infer: 0.0 ms", fg=TEXT_MUTED)
        self.camera_badge.config(text="CAMERA OFF", fg=TEXT_MUTED)
        self.hand_status_label.config(text="No hand detected", fg=TEXT_MUTED)
        self.predicted_letter_label.config(text="-", fg=TEXT_PRIMARY, font=("Segoe UI", 52, "bold"))
        self.stable_label_widget.config(text="Stable: -")
        self.confidence_label.config(text="Confidence: -")
        self.pred_status_label.config(text="Status: Camera stopped", fg=TEXT_MUTED)
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.rec_start_btn.config(state="normal")
        self.rec_stop_btn.config(state="disabled")
        self.dynamic_label_combo.config(state="normal")
        self.rec_progress_label.config(text="0.0s / 2.5s  |  0 frames")

    def _capture_worker(self) -> None:
        """Background worker thread running webcam capture and model inference."""
        while not self._worker_stop.is_set() and self.session is not None and self.session.is_running:
            try:
                state = self.session.process_next_frame()
            except CameraError as exc:
                with self._state_lock:
                    self._worker_error = str(exc)
                break

            if state is not None:
                with self._state_lock:
                    self._latest_state = state
                    if state.auto_committed_word:
                        self._text_dirty = True

            time.sleep(0.002)

    def _refresh_dynamic_label_count(self) -> None:
        if self.session is None:
            return
        label = self.dynamic_label_var.get()
        count = self.session.dynamic_collector.get_label_count(label)
        self.rec_saved_count_label.config(text=f"Saved: {count}")

    def handle_start_recording(self) -> None:
        if self.session is None:
            return
        label = self.dynamic_label_var.get()
        try:
            cleaned = self.session.start_dynamic_recording(label)
        except DynamicDatasetError as exc:
            self.rec_status_label.config(text=str(exc), fg=DANGER_RED)
            return

        self.dynamic_label_var.set(cleaned)
        self._refresh_dynamic_label_count()
        self.rec_start_btn.config(state="disabled")
        self.rec_stop_btn.config(state="normal")
        self.dynamic_label_combo.config(state="disabled")
        self.rec_status_label.config(text=f"Recording '{cleaned}'...", fg=WARN_AMBER)

    def handle_stop_recording(self) -> None:
        if self.session is None:
            return
        try:
            self.session.stop_dynamic_recording()
            label = self.dynamic_label_var.get()
            count = self.session.dynamic_collector.get_label_count(label)
            self.rec_saved_count_label.config(text=f"Saved: {count}")
            self.rec_status_label.config(
                text=f"Saved '{label}' sample #{count}", fg=SUCCESS_GREEN
            )
        except DynamicDatasetError as exc:
            self.rec_status_label.config(text=str(exc), fg=DANGER_RED)
        finally:
            self.rec_start_btn.config(state="normal")
            self.rec_stop_btn.config(state="disabled")
            self.dynamic_label_combo.config(state="normal")
            self.rec_progress_label.config(
                text=f"0.0s / {self.session.dynamic_collector.max_duration_seconds:.1f}s  |  0 frames"
            )

    def _schedule_next_frame(self) -> None:
        self._after_id = self.root.after(self.FRAME_INTERVAL_MS, self._update_loop)

    def _update_loop(self) -> None:
        self._after_id = None
        if self.session is None or not self.session.is_running:
            return

        with self._state_lock:
            err = self._worker_error
            state = self._latest_state
            self._latest_state = None
            text_dirty = self._text_dirty
            self._text_dirty = False

        if err is not None:
            self.handle_stop_camera()
            messagebox.showerror("Camera Error", err)
            return

        if state is not None:
            self._render_frame_state(state)
        if text_dirty:
            self._refresh_text_box()

        self._schedule_next_frame()

    def _render_frame_state(self, state: FrameState) -> None:
        self._latest_stable = state.stable_label

        # Resize frame proportionally to fit preview panel
        rgb = cv2.cvtColor(state.frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        target_w = max(self.preview_container.winfo_width(), 320)
        target_h = max(self.preview_container.winfo_height(), 240)
        pil_img.thumbnail((target_w, target_h), Image.Resampling.BILINEAR)

        self._photo_image = ImageTk.PhotoImage(image=pil_img)
        self.preview_label.config(image=self._photo_image, text="")

        self.fps_label.config(text=f"FPS: {state.fps:.1f}", fg=SUCCESS_GREEN)
        self.latency_label.config(
            text=f"Infer: {state.inference_ms:.1f} ms",
            fg=SUCCESS_GREEN if state.inference_ms < 50.0 else WARN_AMBER,
        )
        self.mode_status_label.config(
            text=f"Selected: {state.selected_mode}  |  Active: {state.active_mode}",
            fg=WARN_AMBER if state.active_mode == SignMode.DYNAMIC.value else ACCENT_BLUE,
        )
        self.hand_status_label.config(
            text=state.hand_status,
            fg=SUCCESS_GREEN if state.hands else WARN_AMBER,
        )

        if state.prediction is None or state.prediction.label == "NO_SIGN":
            self.predicted_letter_label.config(text="-", fg=TEXT_MUTED, font=("Segoe UI", 52, "bold"))
            self.pred_status_label.config(
                text=f"Status: {state.prediction_status}",
                fg=TEXT_MUTED if state.prediction and state.prediction.label == "NO_SIGN" else WARN_AMBER,
            )
        elif state.prediction.label == "Not Trained":
            self.predicted_letter_label.config(
                text="N/A",
                fg=WARN_AMBER,
                font=("Segoe UI", 36, "bold"),
            )
            self.pred_status_label.config(
                text=f"Status: {state.prediction_status}",
                fg=WARN_AMBER,
            )
        elif state.prediction.label == "Uncertain":
            self.predicted_letter_label.config(
                text="Uncertain",
                fg=WARN_AMBER,
                font=("Segoe UI", 28, "bold"),
            )
            self.pred_status_label.config(text="Status: Below confidence threshold", fg=WARN_AMBER)
        else:
            display_text = state.prediction.label.replace("_", " ")
            font_size = 52 if len(display_text) <= 2 else (28 if len(display_text) <= 8 else 22)
            self.predicted_letter_label.config(
                text=display_text,
                fg=SUCCESS_GREEN if state.stable_label else TEXT_PRIMARY,
                font=("Segoe UI", font_size, "bold"),
            )
            self.pred_status_label.config(
                text=f"Status: {state.prediction_status}",
                fg=SUCCESS_GREEN if state.stable_label else ACCENT_BLUE,
            )

        stable_display = state.stable_label.replace("_", " ") if state.stable_label else "-"
        self.stable_label_widget.config(text=f"Stable: {stable_display}")
        self.confidence_label.config(text=f"Confidence: {state.confidence_text}")

        if state.is_recording:
            max_dur = self.session.dynamic_collector.max_duration_seconds if self.session else 2.5
            self.rec_progress_label.config(
                text=f"{state.recording_duration:.1f}s / {max_dur:.1f}s  |  {state.recording_frames} frames"
            )
            self.rec_status_label.config(
                text=state.recording_message,
                fg=WARN_AMBER,
            )
        elif state.recording_saved_path is not None or state.recording_error:
            self.rec_start_btn.config(state="normal")
            self.rec_stop_btn.config(state="disabled")
            self.dynamic_label_combo.config(state="normal")
            self._refresh_dynamic_label_count()
            max_dur = self.session.dynamic_collector.max_duration_seconds if self.session else 2.5
            self.rec_progress_label.config(text=f"0.0s / {max_dur:.1f}s  |  0 frames")
            self.rec_status_label.config(
                text=state.recording_message,
                fg=DANGER_RED if state.recording_error else SUCCESS_GREEN,
            )

    def _refresh_text_box(self) -> None:
        if self.session is None:
            return
        self.text_box.config(state="normal")
        self.text_box.delete("1.0", tk.END)
        self.text_box.insert("1.0", self.session.sentence_builder.text)
        self.text_box.see(tk.END)
        self.text_box.config(state="disabled")

    def handle_add_letter(self) -> None:
        if self.session is None:
            return
        if self.session.sentence_builder.append_sign(self._latest_stable):
            self._refresh_text_box()

    def handle_backspace(self) -> None:
        if self.session is None:
            return
        if self.session.sentence_builder.backspace():
            self._refresh_text_box()

    def handle_undo(self) -> None:
        if self.session is None:
            return
        if self.session.sentence_builder.undo():
            self._refresh_text_box()

    def handle_insert_space(self) -> None:
        if self.session is None:
            return
        self.session.sentence_builder.insert_space()
        self._refresh_text_box()

    def handle_clear_text(self) -> None:
        if self.session is None:
            return
        self.session.sentence_builder.clear()
        self._refresh_text_box()

    def handle_speak_text(self) -> None:
        if self.session is None:
            return
        self.session.speech_manager.speak(
            self.session.sentence_builder.text, interrupt=True
        )

    def handle_stop_speech(self) -> None:
        if self.session is None:
            return
        self.session.speech_manager.stop()

    def handle_toggle_auto_speak(self) -> None:
        if self.session is None:
            return
        self.session.auto_speak = bool(self.auto_speak_var.get())

    def on_close(self) -> None:
        self._worker_stop.set()
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None
        if self.session is not None:
            self.session.shutdown()
        self.root.destroy()
