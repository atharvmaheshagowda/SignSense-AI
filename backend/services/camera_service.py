"""Thread-safe single-instance camera manager for the FastAPI backend."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

from src.camera import CameraError, initialize_camera, read_frame

logger = logging.getLogger("signsense.backend.camera")


class CameraConflictError(RuntimeError):
    """Raised when attempting to open an already active or owned camera."""


def backend_initialize_camera(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
) -> cv2.VideoCapture:
    """Open webcam cleanly for headless backend use (prefers DirectShow on Windows)."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        if cap is not None:
            cap.release()
    return initialize_camera(camera_index=camera_index, width=width, height=height)


def backend_release_camera(cap: Optional[cv2.VideoCapture]) -> None:
    """Release webcam handle safely without invoking OpenCV GUI destroyAllWindows."""
    if cap is not None:
        try:
            if cap.isOpened():
                cap.release()
        except Exception as exc:
            logger.warning("Ignored error while releasing VideoCapture: %s", exc)


class CameraService:
    """Ensures at most one active webcam instance is controlled by the backend."""

    def __init__(
        self,
        camera_index: int = 0,
        init_fn: Callable[..., Any] = backend_initialize_camera,
        read_fn: Callable[[Any], Tuple[bool, Optional[np.ndarray]]] = read_frame,
        release_fn: Callable[[Any], None] = backend_release_camera,
    ) -> None:
        self.camera_index = camera_index
        self._init_fn = init_fn
        self._read_fn = read_fn
        self._release_fn = release_fn
        self._lock = threading.RLock()
        self._cap: Optional[Any] = None
        self._owner: Optional[str] = None
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._cap is not None and bool(self._cap.isOpened())

    @property
    def owner(self) -> Optional[str]:
        with self._lock:
            return self._owner

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def set_camera_index(self, camera_index: int) -> None:
        """Select the webcam device index while the camera is idle."""
        target = int(camera_index)
        if target < 0 or target > 5:
            raise ValueError("Camera device index must be between 0 and 5.")
        with self._lock:
            if self._cap is not None and self._cap.isOpened() and target != self.camera_index:
                raise CameraConflictError(
                    f"Stop active camera ('{self._owner}') before changing camera index."
                )
            self.camera_index = target

    def list_available_indices(self, max_index: int = 3) -> List[int]:
        """Probe available local webcam indices safely when the camera is idle."""
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                return [self.camera_index]

        found: List[int] = []
        for idx in range(max_index + 1):
            cap = (
                cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if sys.platform.startswith("win")
                else cv2.VideoCapture(idx)
            )
            try:
                if cap is not None and cap.isOpened():
                    found.append(idx)
            finally:
                if cap is not None:
                    cap.release()
        return found or [self.camera_index]

    def start(self, owner: str) -> None:
        """Open the webcam exclusively for ``owner`` ('recognition' or 'dataset')."""
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                if self._owner == owner:
                    logger.warning("Camera acquisition blocked: already active for '%s'", owner)
                    raise CameraConflictError(
                        f"Camera is already running for '{owner}'."
                    )
                logger.warning(
                    "Camera acquisition conflict for '%s': currently owned by '%s'",
                    owner,
                    self._owner,
                )
                raise CameraConflictError(
                    f"Camera is currently in use by '{self._owner}'. Stop '{self._owner}' first."
                )

            logger.info(
                "Attempting camera acquisition: owner=%s, camera_index=%d",
                owner,
                self.camera_index,
            )
            try:
                cap = self._init_fn(camera_index=self.camera_index)
                opened = cap is not None and bool(cap.isOpened())
                if not opened:
                    backend_release_camera(cap)
                    raise CameraError(
                        f"Webcam at index {self.camera_index} did not report open status."
                    )
                self._cap = cap
                self._owner = owner
                self._last_error = None
                logger.info(
                    "Camera acquired: owner=%s, camera_index=%d, isOpened=%s",
                    owner,
                    self.camera_index,
                    opened,
                )
            except CameraError as exc:
                self._cap = None
                self._owner = None
                self._last_error = str(exc)
                logger.warning(
                    "Camera acquisition failed: owner=%s, camera_index=%d, error=%s",
                    owner,
                    self.camera_index,
                    exc,
                )
                raise
            except Exception as exc:
                self._cap = None
                self._owner = None
                self._last_error = f"Unexpected camera initialization failure: {exc}"
                logger.exception(
                    "Unexpected camera acquisition failure: owner=%s, camera_index=%d",
                    owner,
                    self.camera_index,
                )
                raise CameraError(self._last_error) from exc

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame; cleans up and raises CameraError on failure."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return False, None
            success, frame = self._read_fn(self._cap)
            if not success or frame is None or frame.size == 0:
                self._last_error = "Camera frame read failed or device disconnected."
                logger.warning(
                    "Camera frame read failure: owner=%s, camera_index=%d",
                    self._owner,
                    self.camera_index,
                )
                self._release_locked()
                raise CameraError(self._last_error)
            return True, frame

    def stop(self, owner: Optional[str] = None) -> None:
        """Release the webcam if owned by ``owner`` (or unconditionally if None)."""
        with self._lock:
            if owner is not None and self._owner is not None and self._owner != owner:
                raise CameraConflictError(
                    f"Cannot stop camera owned by '{self._owner}' from '{owner}'."
                )
            self._release_locked()

    def _release_locked(self) -> None:
        if self._cap is not None:
            prev_owner = self._owner
            try:
                self._release_fn(self._cap)
            finally:
                self._cap = None
                self._owner = None
                logger.info(
                    "Camera released: previous_owner=%s, camera_index=%d",
                    prev_owner,
                    self.camera_index,
                )
