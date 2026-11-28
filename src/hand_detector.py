"""Real-time hand landmark detection using MediaPipe Tasks HandLandmarker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, List, Optional, Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


class HandDetectorError(RuntimeError):
    """Raised when the hand detector cannot be initialized or fails."""


@dataclass
class DetectedHand:
    """Represents a single detected hand with its 21 normalized landmarks."""

    landmarks: List[Any]
    handedness: str = "Unknown"
    score: float = 0.0


class HandDetector:
    """Local CPU hand landmark detector backed by MediaPipe Tasks."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize the MediaPipe HandLandmarker in VIDEO mode.

        Args:
            model_path: Path to the local ``hand_landmarker.task`` asset.
            max_num_hands: Maximum number of hands to detect simultaneously.
            min_detection_confidence: Minimum confidence for hand detection.
            min_presence_confidence: Minimum confidence for hand presence.
            min_tracking_confidence: Minimum confidence for hand tracking.

        Raises:
            HandDetectorError: If the model file is missing or initialization fails.
        """
        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise HandDetectorError(
                f"Hand landmarker model asset not found at '{resolved_path}'. "
                "Place the local MediaPipe 'hand_landmarker.task' file in the models/ directory."
            )

        self.model_path = resolved_path
        self._last_timestamp_ms = -1
        self._landmarker: Optional[vision.HandLandmarker] = None

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise HandDetectorError(f"Failed to initialize MediaPipe HandLandmarker: {exc}") from exc

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> List[DetectedHand]:
        """Detect hands and extract 21 landmarks per hand from a BGR frame.

        Args:
            frame_bgr: Input video frame in BGR format (as returned by OpenCV).
            timestamp_ms: Frame timestamp in milliseconds. If omitted, uses a
                monotonic clock.

        Returns:
            List of ``DetectedHand`` instances (up to ``max_num_hands``).
        """
        if self._landmarker is None:
            raise HandDetectorError("HandDetector has been closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        if timestamp_ms is None:
            timestamp_ms = int(time.perf_counter() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands: List[DetectedHand] = []
        hand_landmarks_list = getattr(result, "hand_landmarks", None) or []
        handedness_list = getattr(result, "handedness", None) or []

        for idx, landmarks in enumerate(hand_landmarks_list):
            label = "Unknown"
            score = 0.0
            if idx < len(handedness_list) and handedness_list[idx]:
                category = handedness_list[idx][0]
                label = getattr(category, "category_name", None) or getattr(
                    category, "display_name", "Unknown"
                )
                score = float(getattr(category, "score", 0.0) or 0.0)
            hands.append(DetectedHand(landmarks=list(landmarks), handedness=label, score=score))

        return hands

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        hands: Sequence[DetectedHand],
    ) -> np.ndarray:
        """Draw hand landmarks and skeleton connections onto the BGR frame."""
        if frame_bgr is None or not hands:
            return frame_bgr

        landmarks_style = vision.drawing_styles.get_default_hand_landmarks_style()
        connections_style = vision.drawing_styles.get_default_hand_connections_style()

        for hand in hands:
            vision.drawing_utils.draw_landmarks(
                frame_bgr,
                hand.landmarks,
                vision.HandLandmarksConnections.HAND_CONNECTIONS,
                landmarks_style,
                connections_style,
            )

        return frame_bgr

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
