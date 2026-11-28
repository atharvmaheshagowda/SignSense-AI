"""Polished Tkinter desktop UI and controller for SignSense AI."""

from __future__ import annotations

from dataclasses import dataclass
import time
import tkinter as tk
from tkinter import messagebox
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.hand_detector import DetectedHand, HandDetector, HandDetectorError
from src.sign_recognizer import (
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)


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


class RecognitionSession:
    """UI-independent controller coordinating camera, detector, recognizer, and buffer."""

    def __init__(
        self,
        recognizer: Optional[SignRecognizer] = None,
        detector: Optional[HandDetector] = None,
        smoother: Optional[PredictionSmoother] = None,
        sentence_builder: Optional[SentenceBuilder] = None,
        camera_index: int = 0,
    ) -> None:
        self.camera_index = camera_index
        self.recognizer = recognizer or SignRecognizer()
        self._detector = detector
        self.smoother = smoother or PredictionSmoother(window_size=8, min_consensus=5)
        self.sentence_builder = sentence_builder or SentenceBuilder()

        self._cap: Optional[cv2.VideoCapture] = None
        self._prev_time: Optional[float] = None
        self._fps: float = 0.0

    @property
    def is_running(self) -> bool:
        """Return True if the webcam is currently active."""
        return self._cap is not None and self._cap.isOpened()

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

    def stop_camera(self) -> None:
        """Stop the webcam and reset transient prediction state."""
        release_camera(self._cap)
        self._cap = None
        self._prev_time = None
        self._fps = 0.0
        self.smoother.reset()

    def shutdown(self) -> None:
        """Release camera and MediaPipe detector resources safely."""
        self.stop_camera()
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def process_next_frame(self) -> Optional[FrameState]:
        """Capture one frame, run detection/recognition, and return FrameState."""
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
        if hands:
            try:
                prediction = self.recognizer.predict_landmarks(hands[0].landmarks)
                stable_label = self.smoother.update(prediction.label)
            except SignRecognizerError:
                stable_label = self.smoother.update(None)
        else:
            stable_label = self.smoother.update(None)

        hand_status = (
            f"Hand detected ({hands[0].handedness})" if hands else "No hand detected"
        )
        if not hands:
            prediction_status = "No hand detected"
            confidence_text = "-"
        elif prediction is None:
            prediction_status = "Waiting"
            confidence_text = "-"
        elif prediction.label == "Uncertain":
            prediction_status = "Uncertain"
            confidence_text = self._format_confidence(prediction)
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

        # Right column: Prediction + Text Builder + Shortcuts
        right_col = tk.Frame(self.root, bg=BG_ROOT)
        right_col.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 14))
        right_col.columnconfigure(0, weight=1)
        right_col.rowconfigure(1, weight=1)

        # Prediction card
        pred_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        pred_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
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
        text_card.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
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
        text_btns.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 12))
        for col in range(4):
            text_btns.columnconfigure(col, weight=1)

        self._make_action_btn(text_btns, "Add Letter", self.handle_add_letter, 0, primary=True)
        self._make_action_btn(text_btns, "Backspace", self.handle_backspace, 1)
        self._make_action_btn(text_btns, "Space", self.handle_insert_space, 2)
        self._make_action_btn(text_btns, "Clear", self.handle_clear_text, 3)

        # Keyboard shortcuts card
        help_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        help_card.grid(row=2, column=0, sticky="ew")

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
        self.root.bind("<space>", lambda _e: self.handle_add_letter())
        self.root.bind("<BackSpace>", lambda _e: self.handle_backspace())
        self.root.bind("<Return>", lambda _e: self.handle_insert_space())
        self.root.bind("<KeyPress-c>", lambda _e: self.handle_clear_text())
        self.root.bind("<KeyPress-C>", lambda _e: self.handle_clear_text())
        self.root.bind("<KeyPress-q>", lambda _e: self.on_close())
        self.root.bind("<KeyPress-Q>", lambda _e: self.on_close())
        self.root.bind("<Escape>", lambda _e: self.on_close())

    def _set_error_state(self, message: str) -> None:
        self.camera_badge.config(text="ERROR", fg=DANGER_RED)
        self.pred_status_label.config(text=f"Error: {message}", fg=DANGER_RED)
        self.start_btn.config(state="disabled")
        messagebox.showerror("SignSense AI Error", message)

    def handle_start_camera(self) -> None:
        if self.session is None or self.session.is_running:
            return
        try:
            self.session.start_camera()
        except (CameraError, HandDetectorError) as exc:
            messagebox.showerror("Camera Error", str(exc))
            self.pred_status_label.config(text=f"Error: {exc}", fg=DANGER_RED)
            return

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.camera_badge.config(text="LIVE", fg=SUCCESS_GREEN)
        self._schedule_next_frame()

    def handle_stop_camera(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

        if self.session is not None:
            self.session.stop_camera()

        self._latest_stable = None
        self._photo_image = None
        self.preview_label.config(
            image="",
            text="Camera is stopped.\nClick 'Start Camera' to begin.",
        )
        self.fps_label.config(text="FPS: 0.0", fg=TEXT_MUTED)
        self.camera_badge.config(text="CAMERA OFF", fg=TEXT_MUTED)
        self.hand_status_label.config(text="No hand detected", fg=TEXT_MUTED)
        self.predicted_letter_label.config(text="-", fg=TEXT_PRIMARY, font=("Segoe UI", 52, "bold"))
        self.stable_label_widget.config(text="Stable: -")
        self.confidence_label.config(text="Confidence: -")
        self.pred_status_label.config(text="Status: Camera stopped", fg=TEXT_MUTED)
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _schedule_next_frame(self) -> None:
        self._after_id = self.root.after(self.FRAME_INTERVAL_MS, self._update_loop)

    def _update_loop(self) -> None:
        self._after_id = None
        if self.session is None or not self.session.is_running:
            return

        try:
            state = self.session.process_next_frame()
        except CameraError as exc:
            self.handle_stop_camera()
            messagebox.showerror("Camera Error", str(exc))
            return

        if state is None:
            return

        self._render_frame_state(state)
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
        self.hand_status_label.config(
            text=state.hand_status,
            fg=SUCCESS_GREEN if state.hands else WARN_AMBER,
        )

        if state.prediction is None:
            self.predicted_letter_label.config(text="-", fg=TEXT_MUTED, font=("Segoe UI", 52, "bold"))
            self.pred_status_label.config(text=f"Status: {state.prediction_status}", fg=WARN_AMBER)
        elif state.prediction.label == "Uncertain":
            self.predicted_letter_label.config(
                text="Uncertain",
                fg=WARN_AMBER,
                font=("Segoe UI", 28, "bold"),
            )
            self.pred_status_label.config(text="Status: Below confidence threshold", fg=WARN_AMBER)
        else:
            self.predicted_letter_label.config(
                text=state.prediction.label,
                fg=SUCCESS_GREEN if state.stable_label else TEXT_PRIMARY,
                font=("Segoe UI", 52, "bold"),
            )
            self.pred_status_label.config(
                text=f"Status: {state.prediction_status}",
                fg=SUCCESS_GREEN if state.stable_label else ACCENT_BLUE,
            )

        self.stable_label_widget.config(
            text=f"Stable: {state.stable_label or '-'}"
        )
        self.confidence_label.config(text=f"Confidence: {state.confidence_text}")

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
        if self.session.sentence_builder.append_letter(self._latest_stable):
            self._refresh_text_box()

    def handle_backspace(self) -> None:
        if self.session is None:
            return
        if self.session.sentence_builder.backspace():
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

    def on_close(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        if self.session is not None:
            self.session.shutdown()
        self.root.destroy()
