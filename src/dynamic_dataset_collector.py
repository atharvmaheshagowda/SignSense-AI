"""Temporal dataset collection and JSON persistence for dynamic ASL signs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from src.landmark_features import (
    LandmarkFeatureError,
    NUM_FEATURES,
    extract_landmark_features,
)
from src.sequence_buffer import SequenceBuffer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DYNAMIC_DATA_DIR = PROJECT_ROOT / "data" / "dynamic" / "raw"
DEFAULT_DYNAMIC_LABELS: Tuple[str, ...] = (
    "NO_SIGN",
    "HELLO",
    "THANK_YOU",
    "YES",
    "NO",
    "PLEASE",
    "J",
    "Z",
)
_LABEL_PATTERN = re.compile(r"^[A-Z0-9_]{1,32}$")


class DynamicDatasetError(RuntimeError):
    """Raised when dynamic dataset validation, recording, or saving fails."""


class DynamicDatasetCollector:
    """Records and saves complete temporal sequences of 63-feature hand landmarks."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DYNAMIC_DATA_DIR,
        max_frames: int = 45,
        min_frames: int = 12,
        max_duration_seconds: float = 2.5,
        session_id: Optional[str] = None,
    ) -> None:
        if max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be positive.")

        self.data_dir = Path(data_dir)
        self.max_duration_seconds = float(max_duration_seconds)
        self.sequence_buffer = SequenceBuffer(
            max_frames=max_frames,
            min_frames=min_frames,
            feature_count=NUM_FEATURES,
        )
        self.session_id = session_id or datetime.now(timezone.utc).strftime(
            "session_%Y%m%d_%H%M%S"
        )

        self._recording: bool = False
        self._active_label: str = ""
        self._start_time: float = 0.0
        self._last_saved_digest: Optional[str] = None
        self.counts: Dict[str, int] = self._scan_existing_counts()

    @property
    def is_recording(self) -> bool:
        """Return True while a dynamic sign sample is actively recording."""
        return self._recording

    @property
    def active_label(self) -> str:
        """Return the label currently being recorded, or empty string."""
        return self._active_label

    @property
    def frame_count(self) -> int:
        """Return number of valid frames captured in the active sample."""
        return len(self.sequence_buffer)

    def get_elapsed_seconds(self, now: Optional[float] = None) -> float:
        """Return elapsed recording time in seconds."""
        if not self._recording:
            return 0.0
        current = time.perf_counter() if now is None else float(now)
        return max(0.0, current - self._start_time)

    @staticmethod
    def normalize_label(label: str) -> str:
        """Validate and normalize a dynamic sign label."""
        if not isinstance(label, str):
            raise DynamicDatasetError("Sign label must be a string.")
        cleaned = label.strip().upper().replace(" ", "_")
        if cleaned == "NONE":
            cleaned = "NO_SIGN"
        if not _LABEL_PATTERN.match(cleaned):
            raise DynamicDatasetError(
                f"Invalid label '{label}'. Use 1-32 alphanumeric or underscore characters."
            )
        return cleaned

    def _scan_existing_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        if not self.data_dir.is_dir():
            return counts
        for label_dir in self.data_dir.iterdir():
            if label_dir.is_dir():
                sample_files = list(label_dir.glob("*.json"))
                if sample_files:
                    counts[label_dir.name.upper()] = len(sample_files)
        return counts

    def get_label_count(self, label: str) -> int:
        """Return saved sample count for ``label``."""
        try:
            cleaned = self.normalize_label(label)
        except DynamicDatasetError:
            return 0
        return self.counts.get(cleaned, 0)

    def get_statistics(self) -> Dict[str, Any]:
        """Return dataset statistics across all recorded dynamic classes."""
        total = sum(self.counts.values())
        return {
            "data_dir": str(self.data_dir),
            "total_samples": total,
            "num_classes": len(self.counts),
            "counts": dict(sorted(self.counts.items())),
        }

    def start_recording(self, label: str, now: Optional[float] = None) -> str:
        """Start recording a new dynamic sign sample for ``label``."""
        if self._recording:
            raise DynamicDatasetError("Recording is already in progress.")
        cleaned = self.normalize_label(label)
        self.sequence_buffer.clear()
        self._active_label = cleaned
        self._recording = True
        self._start_time = time.perf_counter() if now is None else float(now)
        return cleaned

    def cancel_recording(self) -> None:
        """Abort the active recording without saving."""
        self._recording = False
        self._active_label = ""
        self._start_time = 0.0
        self.sequence_buffer.clear()

    def record_landmarks(
        self,
        landmarks: Optional[Sequence[Any]],
        now: Optional[float] = None,
    ) -> Tuple[bool, bool, Optional[str]]:
        """Record one frame of landmarks if recording is active.

        Returns:
            ``(frame_added, should_stop, warning_message)``
        """
        if not self._recording:
            return False, False, None

        elapsed = self.get_elapsed_seconds(now=now)
        if elapsed >= self.max_duration_seconds:
            return False, True, None

        if landmarks is None or len(landmarks) == 0:
            # Never fabricate or save no-hand frames as valid sign frames.
            return False, False, "No hand detected (frame skipped)"

        try:
            features = extract_landmark_features(landmarks)
        except LandmarkFeatureError as exc:
            return False, False, str(exc)

        self.sequence_buffer.add_frame(features)
        reached_max = len(self.sequence_buffer) >= self.sequence_buffer.max_frames
        return True, reached_max, None

    def stop_and_save(self) -> Path:
        """Stop recording, validate sequence length/shape, and save JSON sample."""
        if not self._recording:
            raise DynamicDatasetError("No active recording to save.")

        label = self._active_label
        self._recording = False
        self._active_label = ""
        self._start_time = 0.0

        if not self.sequence_buffer.is_ready:
            count = len(self.sequence_buffer)
            self.sequence_buffer.clear()
            raise DynamicDatasetError(
                f"Incomplete sample for '{label}': captured {count} frames, "
                f"minimum required is {self.sequence_buffer.min_frames}."
            )

        arr = self.sequence_buffer.to_array()
        self.sequence_buffer.clear()

        if arr.ndim != 2 or arr.shape[1] != NUM_FEATURES or not np.all(np.isfinite(arr)):
            raise DynamicDatasetError(
                f"Invalid sequence shape {arr.shape}; expected (N, {NUM_FEATURES}) finite floats."
            )

        digest = hashlib.sha256(arr.tobytes()).hexdigest()
        if digest == self._last_saved_digest:
            raise DynamicDatasetError("Duplicate sequence detected; sample was not saved.")

        now_utc = datetime.now(timezone.utc)
        sample_id = f"{label}_{now_utc.strftime('%Y%m%d_%H%M%S_%f')}"
        label_dir = self.data_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        out_path = label_dir / f"{sample_id}.json"

        payload = {
            "sample_id": sample_id,
            "label": label,
            "sequence_length": int(arr.shape[0]),
            "feature_count": int(arr.shape[1]),
            "timestamp": now_utc.isoformat(),
            "session_id": self.session_id,
            "frames": np.round(arr, 6).tolist(),
        }

        try:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            raise DynamicDatasetError(f"Failed to save sample '{out_path}': {exc}") from exc

        self._last_saved_digest = digest
        self.counts[label] = self.counts.get(label, 0) + 1
        return out_path
