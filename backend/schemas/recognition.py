"""Pydantic schemas for recognition, mode control, and WebSocket events."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class RecognitionModeSchema(str, Enum):
    """Supported recognition modes exposed by the API."""

    AUTO = "AUTO"
    STATIC = "STATIC"
    DYNAMIC = "DYNAMIC"


class ModeUpdateRequest(BaseModel):
    """Request body for POST /api/recognition/mode."""

    mode: RecognitionModeSchema


class SentenceAddRequest(BaseModel):
    """Optional sign override when manually appending to the sentence."""

    sign: Optional[str] = None


class SpeechSpeakRequest(BaseModel):
    """Optional text override for offline speech playback."""

    text: Optional[str] = None
    interrupt: bool = True


class RecognitionStatusResponse(BaseModel):
    """Current runtime status of the recognition pipeline."""

    camera_running: bool
    camera_owner: Optional[str] = None
    selected_mode: RecognitionModeSchema
    active_pipeline: Literal["STATIC", "DYNAMIC"]
    hand_detected: bool
    handedness: Optional[str] = None
    landmarks: list[list[float]] = Field(default_factory=list)
    fps: float
    inference_ms: float
    current_label: Optional[str] = None
    stable_label: Optional[str] = None
    committed_sign: Optional[str] = None
    confidence: Optional[float] = None
    score_type: str = "none"
    status_message: str = "Ready"
    sentence_text: str = ""
    is_recording_dataset: bool = False
    last_error: Optional[str] = None


class DatasetStartRequest(BaseModel):
    """Request body for POST /api/dataset/start."""

    label: str = Field(..., min_length=1, max_length=32)
    keep_camera_open: bool = False


class DatasetStatusResponse(BaseModel):
    """Status and statistics for dynamic & static datasets."""

    lifecycle_state: Literal[
        "IDLE", "ACQUIRING_CAMERA", "CAMERA_READY", "RECORDING", "SAVING", "ERROR"
    ] = "IDLE"
    recording: bool
    active_label: str
    frames_captured: int
    elapsed_seconds: float
    max_duration_seconds: float
    dynamic_total_samples: int
    dynamic_counts: dict[str, int]
    dynamic_session_counts: dict[str, int] = Field(default_factory=dict)
    static_csv_exists: bool
    static_total_samples: int
    last_saved_path: Optional[str] = None
    last_error: Optional[str] = None
    status_message: str = "Ready"
    camera_owner: Optional[str] = None
    camera_open: bool = False
    hand_detected: bool = False


class DatasetLabelsResponse(BaseModel):
    """Supported static and dynamic labels."""

    static_classes: list[str]
    dynamic_preset_labels: list[str]
    recorded_dynamic_labels: list[str]


WebSocketEventType = Literal[
    "connection_status",
    "camera_status",
    "recognition_update",
    "recognition_prediction",
    "confidence",
    "recognition_mode",
    "hand_detection",
    "inference_latency",
    "error",
]


class WebSocketEvent(BaseModel):
    """Typed WebSocket envelope for ws://127.0.0.1:8000/ws/recognition."""

    type: WebSocketEventType
    timestamp: str
    payload: dict[str, Any]
