"""Recognition mode manager supporting AUTO, STATIC, and DYNAMIC modes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence

from src.motion_detector import MotionDetector


class SignMode(str, Enum):
    """User-selectable recognition modes."""

    AUTO = "AUTO"
    STATIC = "STATIC"
    DYNAMIC = "DYNAMIC"


@dataclass(frozen=True)
class ModeState:
    """Current selected and active recognition mode state."""

    selected_mode: SignMode
    active_mode: SignMode
    mode_changed: bool
    motion_level: float


class ModeManager:
    """Manages manual mode locking and automatic motion-based mode switching."""

    def __init__(
        self,
        initial_mode: SignMode = SignMode.AUTO,
        motion_detector: Optional[MotionDetector] = None,
    ) -> None:
        self.motion_detector = motion_detector or MotionDetector()
        self._selected_mode: SignMode = self._parse_mode(initial_mode)
        self._active_mode: SignMode = (
            SignMode.DYNAMIC if self._selected_mode == SignMode.DYNAMIC else SignMode.STATIC
        )

    @staticmethod
    def _parse_mode(mode: SignMode | str) -> SignMode:
        if isinstance(mode, SignMode):
            return mode
        try:
            return SignMode(str(mode).strip().upper())
        except ValueError as exc:
            raise ValueError(
                f"Unsupported mode '{mode}'. Expected AUTO, STATIC, or DYNAMIC."
            ) from exc

    @property
    def selected_mode(self) -> SignMode:
        """Return the mode selected by the user."""
        return self._selected_mode

    @property
    def active_mode(self) -> SignMode:
        """Return the currently active pipeline (STATIC or DYNAMIC)."""
        return self._active_mode

    def set_mode(self, mode: SignMode | str) -> bool:
        """Set the recognition mode. Returns True if the mode changed."""
        parsed = self._parse_mode(mode)
        changed = parsed != self._selected_mode
        self._selected_mode = parsed
        self.motion_detector.reset()

        if parsed == SignMode.STATIC:
            changed = changed or (self._active_mode != SignMode.STATIC)
            self._active_mode = SignMode.STATIC
        elif parsed == SignMode.DYNAMIC:
            changed = changed or (self._active_mode != SignMode.DYNAMIC)
            self._active_mode = SignMode.DYNAMIC
        else:
            # AUTO starts in STATIC until sustained motion is detected
            changed = changed or (self._active_mode != SignMode.STATIC)
            self._active_mode = SignMode.STATIC

        return changed

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        timestamp: Optional[float] = None,
    ) -> ModeState:
        """Evaluate the current frame landmarks and return updated ModeState."""
        if self._selected_mode == SignMode.STATIC:
            self._active_mode = SignMode.STATIC
            return ModeState(
                selected_mode=self._selected_mode,
                active_mode=self._active_mode,
                mode_changed=False,
                motion_level=0.0,
            )

        if self._selected_mode == SignMode.DYNAMIC:
            self._active_mode = SignMode.DYNAMIC
            return ModeState(
                selected_mode=self._selected_mode,
                active_mode=self._active_mode,
                mode_changed=False,
                motion_level=0.0,
            )

        is_dynamic, motion_level = self.motion_detector.update(
            landmarks, timestamp=timestamp
        )
        new_active = SignMode.DYNAMIC if is_dynamic else SignMode.STATIC
        mode_changed = new_active != self._active_mode
        self._active_mode = new_active

        return ModeState(
            selected_mode=self._selected_mode,
            active_mode=self._active_mode,
            mode_changed=mode_changed,
            motion_level=motion_level,
        )
