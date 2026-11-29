"""Motion detection with temporal windowing, hysteresis, and cooldown."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Deque, Optional, Sequence

import numpy as np

from src.landmark_features import NUM_LANDMARKS


@dataclass(frozen=True)
class MotionConfig:
    """Configuration parameters for automatic static vs. dynamic motion detection."""

    window_size: int = 6
    enter_dynamic_threshold: float = 0.025
    exit_dynamic_threshold: float = 0.012
    min_dynamic_frames: int = 3
    min_static_frames: int = 4
    cooldown_seconds: float = 0.75


class MotionDetector:
    """Detects sustained hand motion while filtering out natural hand jitter."""

    def __init__(self, config: Optional[MotionConfig] = None) -> None:
        self.config = config or MotionConfig()
        if self.config.window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if self.config.exit_dynamic_threshold > self.config.enter_dynamic_threshold:
            raise ValueError(
                "exit_dynamic_threshold must be <= enter_dynamic_threshold for hysteresis."
            )

        self._prev_coords: Optional[np.ndarray] = None
        self._motion_window: Deque[float] = deque(maxlen=self.config.window_size)
        self._is_dynamic: bool = False
        self._last_switch_time: float = float("-inf")

    @property
    def is_dynamic(self) -> bool:
        """Return True if sustained dynamic motion is currently active."""
        return self._is_dynamic

    @staticmethod
    def _to_coords(landmarks: Sequence[Any]) -> np.ndarray:
        coords = []
        for lm in landmarks:
            if hasattr(lm, "x") and hasattr(lm, "y") and hasattr(lm, "z"):
                coords.append((float(lm.x), float(lm.y), float(lm.z)))
            elif isinstance(lm, (tuple, list, np.ndarray)) and len(lm) == 3:
                coords.append((float(lm[0]), float(lm[1]), float(lm[2])))
            else:
                raise ValueError("Invalid landmark format.")
        arr = np.asarray(coords, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Landmarks contain non-finite values.")
        return arr

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        timestamp: Optional[float] = None,
    ) -> tuple[bool, float]:
        """Update motion state from current frame landmarks.

        Returns:
            ``(is_dynamic, average_motion)``
        """
        if landmarks is None or len(landmarks) != NUM_LANDMARKS:
            self.reset()
            return False, 0.0

        try:
            coords = self._to_coords(landmarks)
        except ValueError:
            self.reset()
            return False, 0.0

        now = time.perf_counter() if timestamp is None else float(timestamp)

        if self._prev_coords is None:
            self._prev_coords = coords
            return self._is_dynamic, 0.0

        displacement = float(np.mean(np.linalg.norm(coords - self._prev_coords, axis=1)))
        self._prev_coords = coords
        self._motion_window.append(displacement)
        avg_motion = float(sum(self._motion_window) / len(self._motion_window))

        cooldown_elapsed = (now - self._last_switch_time) >= self.config.cooldown_seconds
        if not self._is_dynamic:
            dynamic_hits = sum(
                1 for m in self._motion_window if m >= self.config.enter_dynamic_threshold
            )
            if dynamic_hits >= self.config.min_dynamic_frames and cooldown_elapsed:
                self._is_dynamic = True
                self._last_switch_time = now
        else:
            static_hits = sum(
                1 for m in self._motion_window if m <= self.config.exit_dynamic_threshold
            )
            if static_hits >= self.config.min_static_frames and cooldown_elapsed:
                self._is_dynamic = False
                self._last_switch_time = now

        return self._is_dynamic, avg_motion

    def reset(self) -> None:
        """Reset motion history and return to static state."""
        self._prev_coords = None
        self._motion_window.clear()
        self._is_dynamic = False
        self._last_switch_time = float("-inf")
