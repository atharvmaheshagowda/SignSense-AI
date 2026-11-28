"""Webcam initialization, frame capture, and cleanup utilities."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be initialized or accessed."""


def initialize_camera(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
) -> cv2.VideoCapture:
    """Open the webcam and configure its frame dimensions.

    Args:
        camera_index: Index of the camera device (0 is usually the built-in webcam).
        width: Desired frame width in pixels.
        height: Desired frame height in pixels.

    Returns:
        An opened ``cv2.VideoCapture`` instance.

    Raises:
        CameraError: If the camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise CameraError(
            f"Could not open webcam at index {camera_index}. "
            "Check that a camera is connected and not in use by another application."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_frame(cap: Optional[cv2.VideoCapture]) -> Tuple[bool, Optional[np.ndarray]]:
    """Capture a single BGR frame from an active webcam.

    Args:
        cap: An opened ``cv2.VideoCapture`` instance.

    Returns:
        A ``(success, frame)`` tuple. If capture fails or ``cap`` is closed,
        returns ``(False, None)``.
    """
    if cap is None or not cap.isOpened():
        return False, None

    success, frame = cap.read()
    if not success or frame is None:
        return False, None

    return True, frame


def release_camera(cap: Optional[cv2.VideoCapture]) -> None:
    """Release the webcam and close any open OpenCV windows.

    Args:
        cap: The ``cv2.VideoCapture`` instance to release, or ``None``.
    """
    if cap is not None and cap.isOpened():
        cap.release()
    cv2.destroyAllWindows()
