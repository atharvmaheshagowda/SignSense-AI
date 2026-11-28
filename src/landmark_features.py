"""Convert 21 MediaPipe hand landmarks into 63 normalized numerical features."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

ASL_STATIC_CLASSES: tuple[str, ...] = (
    "A", "B", "C", "D", "E", "F", "G", "H",
    "I", "K", "L", "M", "N", "O", "P", "Q",
    "R", "S", "T", "U", "V", "W", "X", "Y",
)

NUM_LANDMARKS = 21
NUM_COORDS_PER_LANDMARK = 3
NUM_FEATURES = NUM_LANDMARKS * NUM_COORDS_PER_LANDMARK
MIN_VALID_SCALE = 1e-6


class LandmarkFeatureError(ValueError):
    """Raised when hand landmarks cannot be converted into valid features."""


def _extract_xyz(landmark: Any) -> tuple[float, float, float]:
    """Read (x, y, z) coordinates from a MediaPipe landmark or 3-element sequence."""
    if hasattr(landmark, "x") and hasattr(landmark, "y") and hasattr(landmark, "z"):
        return float(landmark.x), float(landmark.y), float(landmark.z)
    if isinstance(landmark, (tuple, list, np.ndarray)) and len(landmark) == 3:
        return float(landmark[0]), float(landmark[1]), float(landmark[2])
    raise LandmarkFeatureError("Each landmark must expose (x, y, z) coordinates.")


def extract_landmark_features(landmarks: Sequence[Any]) -> np.ndarray:
    """Convert 21 hand landmarks into 63 wrist-centered, scale-normalized features.

    Steps:
        1. Validate that exactly 21 landmarks with finite (x, y, z) values exist.
        2. Translate all landmarks relative to the wrist (landmark index 0).
        3. Divide uniformly by the maximum Euclidean distance from the wrist
           to preserve relative finger and joint geometry.

    Args:
        landmarks: Sequence of 21 hand landmarks.

    Returns:
        A 1D NumPy ``float64`` array of shape ``(63,)`` with finite values.

    Raises:
        LandmarkFeatureError: If landmarks are missing, malformed, non-finite,
            or have zero/invalid hand scale.
    """
    if landmarks is None or len(landmarks) != NUM_LANDMARKS:
        actual = 0 if landmarks is None else len(landmarks)
        raise LandmarkFeatureError(
            f"Expected {NUM_LANDMARKS} landmarks, got {actual}."
        )

    coords = np.array([_extract_xyz(lm) for lm in landmarks], dtype=np.float64)
    if coords.shape != (NUM_LANDMARKS, NUM_COORDS_PER_LANDMARK):
        raise LandmarkFeatureError(f"Unexpected landmark shape: {coords.shape}.")
    if not np.all(np.isfinite(coords)):
        raise LandmarkFeatureError("Landmarks contain non-finite (NaN or Inf) values.")

    wrist = coords[0]
    relative = coords - wrist

    distances = np.linalg.norm(relative, axis=1)
    scale = float(np.max(distances))
    if not np.isfinite(scale) or scale <= MIN_VALID_SCALE:
        raise LandmarkFeatureError(
            f"Invalid hand scale ({scale}); cannot normalize degenerate landmarks."
        )

    normalized = (relative / scale).reshape(NUM_FEATURES)
    if not np.all(np.isfinite(normalized)):
        raise LandmarkFeatureError("Normalized features contain non-finite values.")

    return normalized
