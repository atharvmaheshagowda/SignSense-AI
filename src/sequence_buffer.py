"""Temporal sequence buffer for dynamic (motion-based) sign recognition."""

from __future__ import annotations

from collections import deque
from typing import Deque, Sequence

import numpy as np

from src.landmark_features import NUM_FEATURES


class SequenceBuffer:
    """Fixed-capacity sliding window storing normalized 63-feature landmark frames."""

    def __init__(
        self,
        max_frames: int = 30,
        min_frames: int = 15,
        feature_count: int = NUM_FEATURES,
    ) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be at least 1.")
        if not 1 <= min_frames <= max_frames:
            raise ValueError("min_frames must be between 1 and max_frames.")
        if feature_count < 1:
            raise ValueError("feature_count must be at least 1.")

        self.max_frames = max_frames
        self.min_frames = min_frames
        self.feature_count = feature_count
        self._frames: Deque[np.ndarray] = deque(maxlen=max_frames)

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def is_ready(self) -> bool:
        """Return True when enough frames have been buffered for sequence inference."""
        return len(self._frames) >= self.min_frames

    def add_frame(self, features: Sequence[float] | np.ndarray) -> None:
        """Validate and append a single 63-feature frame vector."""
        if features is None or len(features) != self.feature_count:
            actual = 0 if features is None else len(features)
            raise ValueError(
                f"Expected {self.feature_count} features, got {actual}."
            )
        arr = np.asarray(features, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Sequence frame features must be finite.")
        self._frames.append(arr)

    def to_array(self) -> np.ndarray:
        """Return buffered frames as a 2D array of shape ``(num_frames, feature_count)``."""
        if not self._frames:
            return np.empty((0, self.feature_count), dtype=np.float32)
        return np.stack(list(self._frames), axis=0)

    def to_padded_array(self) -> np.ndarray:
        """Return a fixed-shape ``(max_frames, feature_count)`` array (left-padded)."""
        out = np.zeros((self.max_frames, self.feature_count), dtype=np.float32)
        if not self._frames:
            return out
        stacked = self.to_array()
        out[-len(stacked) :] = stacked
        return out

    def clear(self) -> None:
        """Clear all buffered frames."""
        self._frames.clear()
