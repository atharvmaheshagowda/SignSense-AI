"""Pydantic schemas for health, system status, models, training, history, analytics, and settings."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from backend.schemas.recognition import RecognitionStatusResponse


class HealthResponse(BaseModel):
    """Response for GET /api/health."""

    status: str
    service: str
    version: str
    timestamp: str


class ComponentReadiness(BaseModel):
    """Availability status of a local AI engine component."""

    available: bool
    ready: bool
    detail: str


class SystemStatusResponse(BaseModel):
    """Response for GET /api/system/status."""

    status: str
    offline_only: bool = True
    camera: ComponentReadiness
    hand_detector: ComponentReadiness
    static_model: ComponentReadiness
    dynamic_model: ComponentReadiness
    speech_engine: ComponentReadiness
    dataset: ComponentReadiness
    active_websocket_clients: int = 0


class ModelSummaryItem(BaseModel):
    """Metadata summary for one local trained model."""

    id: str
    name: str
    model_type: str
    artifact_path: str
    exists: bool
    loaded: bool
    feature_count: Optional[int] = None
    classes: list[str] = Field(default_factory=list)
    dataset_size: Optional[int] = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    notes: Optional[str] = None
    total_params: Optional[int] = None
    architecture_layers: list[dict[str, str]] = Field(default_factory=list)
    split_sizes: dict[str, int] = Field(default_factory=dict)
    training_date: Optional[str] = None
    per_class_metrics: list[dict[str, Any]] = Field(default_factory=list)
    confusion_matrix: list[list[int]] = Field(default_factory=list)
    evaluation_report_text: Optional[str] = None
    measured_latency_ms: Optional[float] = None


class ModelsListResponse(BaseModel):
    """Response for GET /api/models."""

    models: list[ModelSummaryItem]


class ModelsStatusResponse(BaseModel):
    """Response for GET /api/models/status."""

    static_ready: bool
    dynamic_ready: bool
    hand_landmarker_ready: bool
    static_error: Optional[str] = None
    dynamic_error: Optional[str] = None


class DynamicTrainRequest(BaseModel):
    """Optional overrides for triggering dynamic LSTM retraining."""

    epochs: int = Field(80, ge=5, le=200)
    batch_size: int = Field(8, ge=2, le=64)


class TrainingJobStatusResponse(BaseModel):
    """Managed background training job state and captured stdout/stderr log lines."""

    status: Literal["idle", "running", "validating", "succeeded", "failed"]
    job_id: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    epochs: int = 80
    batch_size: int = 8
    validation_passed: Optional[bool] = None
    model_reloaded: Optional[bool] = None
    error_stage: Optional[Literal["training", "validation"]] = None
    error: Optional[str] = None
    logs: list[str] = Field(default_factory=list)


class BackendRuntimeSettings(BaseModel):
    """Configurable runtime parameters for the local recognition engine."""

    default_mode: Literal["AUTO", "STATIC", "DYNAMIC"] = "AUTO"
    camera_index: int = Field(0, ge=0, le=5)
    static_confidence_threshold: float = Field(0.60, ge=0.1, le=1.0)
    dynamic_confidence_threshold: float = Field(0.65, ge=0.1, le=1.0)
    static_smoothing_window: int = Field(8, ge=1, le=30)
    dynamic_smoothing_window: int = Field(5, ge=1, le=20)
    duplicate_cooldown_seconds: float = Field(1.5, ge=0.0, le=10.0)
    dynamic_inference_interval_seconds: float = Field(0.20, ge=0.05, le=2.0)
    motion_enter_threshold: float = Field(0.025, ge=0.005, le=0.2)
    motion_exit_threshold: float = Field(0.012, ge=0.001, le=0.2)
    auto_speak: bool = False
    speech_rate: int = Field(0, ge=-10, le=10)
    mirror_camera: bool = True

    @model_validator(mode="after")
    def validate_hysteresis(self) -> "BackendRuntimeSettings":
        if self.motion_exit_threshold > self.motion_enter_threshold:
            raise ValueError(
                "motion_exit_threshold must be less than or equal to motion_enter_threshold."
            )
        return self


class CameraListResponse(BaseModel):
    """Available local camera device indices."""

    selected_index: int
    available_indices: list[int]


class SpeechStatusResponse(BaseModel):
    """Offline Windows speech synthesizer status."""

    available: bool
    speaking: bool
    rate: int
    engine: str
    last_error: Optional[str] = None


class HistoryEntrySchema(BaseModel):
    """One persisted committed recognition event."""

    id: str
    timestamp: str
    sign: str
    confidence: Optional[float] = None
    mode: Literal["AUTO", "STATIC", "DYNAMIC"]
    pipeline: Literal["STATIC", "DYNAMIC"]
    spoken: bool = False


class HistoryListResponse(BaseModel):
    """Response for GET /api/history."""

    total: int
    filtered_count: int
    entries: list[HistoryEntrySchema]


class AnalyticsLatencySummary(BaseModel):
    """Measured runtime latency statistics accumulated in the live engine."""

    sample_count: int
    avg_end_to_end_ms: Optional[float] = None
    static_sample_count: int = 0
    avg_static_ms: Optional[float] = None
    dynamic_sample_count: int = 0
    avg_dynamic_ms: Optional[float] = None
    avg_fps: Optional[float] = None
    note: str


class AnalyticsResponse(BaseModel):
    """Real project analytics aggregated from datasets, models, history, and runtime."""

    generated_at: str
    static_dataset_samples: int
    static_class_count: int
    dynamic_dataset_samples: int
    dynamic_label_counts: dict[str, int]
    dynamic_session_counts: dict[str, int]
    dynamic_sequence_stats: dict[str, Any] = Field(default_factory=dict)
    total_recognition_events: int
    static_recognition_events: int
    dynamic_recognition_events: int
    mode_usage: dict[str, int]
    prediction_distribution: list[dict[str, Any]]
    confidence_buckets: list[dict[str, Any]]
    daily_frequency: list[dict[str, Any]]
    runtime_latency: AnalyticsLatencySummary
    model_metrics: list[dict[str, Any]]
    history_note: str


class OverviewSummaryResponse(BaseModel):
    """Consolidated real backend overview summary."""

    system: SystemStatusResponse
    recognition: RecognitionStatusResponse
    models: list[ModelSummaryItem]
    static_dataset_samples: int
    dynamic_dataset_samples: int
    supported_static_labels: int
    supported_dynamic_labels: int
    recent_history: list[HistoryEntrySchema]
    total_history_events: int
