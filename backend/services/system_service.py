"""System status, model metadata inspection, runtime settings persistence, analytics, and overview."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.config import BackendSettings, PROJECT_ROOT
from backend.schemas.system import (
    AnalyticsLatencySummary,
    AnalyticsResponse,
    BackendRuntimeSettings,
    ComponentReadiness,
    HealthResponse,
    HistoryEntrySchema,
    ModelsListResponse,
    ModelsStatusResponse,
    ModelSummaryItem,
    OverviewSummaryResponse,
    SystemStatusResponse,
)
from backend.services.ai_engine import AIEngine
from backend.services.camera_service import CameraService
from backend.services.dataset_service import DatasetService
from backend.services.history_service import HistoryService
from backend.services.recognition_service import RecognitionService
from src.dataset_collector import DEFAULT_DATASET_PATH
from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_DATA_DIR
from src.dynamic_sign_recognizer import (
    DEFAULT_DYNAMIC_METADATA_PATH,
    DEFAULT_DYNAMIC_MODEL_PATH,
)
from src.hand_detector import DEFAULT_MODEL_PATH as HAND_LANDMARKER_PATH
from src.sign_recognizer import (
    DEFAULT_METADATA_PATH as STATIC_METADATA_PATH,
    DEFAULT_MODEL_PATH as STATIC_MODEL_PATH,
)

logger = logging.getLogger("signsense.backend.system")

STATIC_REPORT_TXT_PATH = PROJECT_ROOT / "reports" / "evaluation_report.txt"
DYNAMIC_REPORT_TXT_PATH = PROJECT_ROOT / "reports" / "dynamic_evaluation_report.txt"


def load_persisted_settings(
    settings_path: Optional[Path],
    fallback_camera_index: int = 0,
) -> BackendRuntimeSettings:
    """Restore validated settings from local JSON, or return calibrated defaults."""
    base = BackendRuntimeSettings(camera_index=max(0, min(5, fallback_camera_index)))
    if settings_path is None or not settings_path.is_file():
        return base
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        return BackendRuntimeSettings.model_validate(raw)
    except Exception as exc:
        logger.warning(
            "Corrupted or invalid settings file at %s (%s); using calibrated defaults.",
            settings_path,
            exc,
        )
        return base


class SystemService:
    """Aggregates system health, model metadata, settings persistence, analytics, and overview."""

    def __init__(
        self,
        settings: BackendSettings,
        ai_engine: AIEngine,
        camera_service: CameraService,
        ws_count_fn: Any = None,
        recognition_service: Optional[RecognitionService] = None,
        dataset_service: Optional[DatasetService] = None,
        history_service: Optional[HistoryService] = None,
        settings_path: Optional[Path] = None,
    ) -> None:
        self.backend_settings = settings
        self.ai_engine = ai_engine
        self.camera_service = camera_service
        self._ws_count_fn = ws_count_fn or (lambda: 0)
        self.recognition_service = recognition_service
        self.dataset_service = dataset_service
        self.history_service = history_service
        self.settings_path = Path(settings_path) if settings_path is not None else None

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=self.backend_settings.app_name,
            version=self.backend_settings.app_version,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def get_system_status(self) -> SystemStatusResponse:
        static_loaded = self.ai_engine.static_recognizer is not None
        dynamic_loaded = (
            self.ai_engine.dynamic_recognizer is not None
            and self.ai_engine.dynamic_recognizer.is_trained
        )
        hand_asset_ok = self.ai_engine.hand_landmarker_available
        dynamic_stats = self.ai_engine.dynamic_collector.get_statistics()
        speech_status = self.ai_engine.speech_service.get_status()

        return SystemStatusResponse(
            status="ok" if (static_loaded and hand_asset_ok) else "degraded",
            offline_only=True,
            camera=ComponentReadiness(
                available=True,
                ready=self.camera_service.is_running,
                detail=(
                    f"Active ({self.camera_service.owner}, device {self.camera_service.camera_index})"
                    if self.camera_service.is_running
                    else f"Idle (device {self.camera_service.camera_index})"
                ),
            ),
            hand_detector=ComponentReadiness(
                available=hand_asset_ok,
                ready=self.ai_engine.hand_detector_ready,
                detail=(
                    "MediaPipe HandLandmarker asset present"
                    if hand_asset_ok
                    else f"Missing {HAND_LANDMARKER_PATH}"
                ),
            ),
            static_model=ComponentReadiness(
                available=STATIC_MODEL_PATH.is_file(),
                ready=static_loaded,
                detail=(
                    "SVM RBF classifier loaded"
                    if static_loaded
                    else (self.ai_engine.static_error or "Not loaded")
                ),
            ),
            dynamic_model=ComponentReadiness(
                available=DEFAULT_DYNAMIC_MODEL_PATH.is_file(),
                ready=dynamic_loaded,
                detail=(
                    "Keras LSTM classifier loaded"
                    if dynamic_loaded
                    else (self.ai_engine.dynamic_error or "Not loaded")
                ),
            ),
            speech_engine=ComponentReadiness(
                available=bool(speech_status.get("available", True)),
                ready=not bool(speech_status.get("last_error")),
                detail=speech_status.get("last_error")
                or f"{speech_status.get('engine')} · rate {speech_status.get('rate', 0)}",
            ),
            dataset=ComponentReadiness(
                available=DEFAULT_DATASET_PATH.is_file() or DEFAULT_DYNAMIC_DATA_DIR.is_dir(),
                ready=True,
                detail=f"Dynamic samples: {dynamic_stats['total_samples']}",
            ),
            active_websocket_clients=int(self._ws_count_fn()),
        )

    @staticmethod
    def _read_json_safe(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _read_text_safe(path: Path, max_chars: int = 8000) -> Optional[str]:
        if not path.is_file():
            return None
        try:
            content = path.read_text(encoding="utf-8").strip()
            return content[:max_chars] if content else None
        except OSError:
            return None

    @staticmethod
    def _format_per_class_metrics(raw: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw, dict):
            return []
        rows: List[Dict[str, Any]] = []
        for label, values in raw.items():
            if not isinstance(values, dict):
                continue
            rows.append(
                {
                    "label": str(label),
                    "precision": float(values.get("precision", 0.0)),
                    "recall": float(values.get("recall", 0.0)),
                    "f1": float(values.get("f1", 0.0)),
                    "support": int(values.get("support", 0)),
                }
            )
        return rows

    def get_models(self) -> ModelsListResponse:
        static_meta = self._read_json_safe(STATIC_METADATA_PATH)
        dynamic_meta = self._read_json_safe(DEFAULT_DYNAMIC_METADATA_PATH)
        latency = (
            self.recognition_service.get_latency_stats()
            if self.recognition_service is not None
            else {}
        )

        static_test = static_meta.get("test_metrics", {})
        static_item = ModelSummaryItem(
            id="static-svm",
            name="Static ASL Alphabet Classifier",
            model_type=str(static_meta.get("selected_model_type", "SVC (RBF)")),
            artifact_path="models/sign_classifier.joblib",
            exists=STATIC_MODEL_PATH.is_file(),
            loaded=self.ai_engine.static_recognizer is not None,
            feature_count=static_meta.get("feature_count"),
            classes=list(static_meta.get("supported_labels", [])),
            dataset_size=static_meta.get("dataset_size"),
            metrics={
                "test_accuracy": static_test.get("accuracy"),
                "macro_precision": static_test.get("macro_precision"),
                "macro_recall": static_test.get("macro_recall"),
                "macro_f1": static_test.get("macro_f1"),
            },
            notes=static_meta.get("data_leakage_note"),
            split_sizes={
                str(k): int(v)
                for k, v in static_meta.get("split_sizes", {}).items()
                if isinstance(v, (int, float))
            },
            training_date=static_meta.get("training_date"),
            per_class_metrics=self._format_per_class_metrics(
                static_test.get("per_class")
            ),
            evaluation_report_text=self._read_text_safe(STATIC_REPORT_TXT_PATH),
            measured_latency_ms=latency.get("avg_static_ms"),
        )

        dyn_eval = dynamic_meta.get("evaluation_metrics", {})
        dyn_arch = dynamic_meta.get("model_architecture", {})
        dyn_layers = [
            {"name": str(layer.get("name", "")), "type": str(layer.get("type", ""))}
            for layer in dyn_arch.get("layers", [])
            if isinstance(layer, dict)
        ]
        dyn_confusion = [
            [int(cell) for cell in row]
            for row in dyn_eval.get("confusion_matrix", [])
            if isinstance(row, list)
        ]
        dynamic_item = ModelSummaryItem(
            id="dynamic-lstm",
            name="Dynamic ASL Sequence Classifier",
            model_type=str(dynamic_meta.get("model_type", "Keras LSTM")),
            artifact_path="models/dynamic_sign_model.keras",
            exists=DEFAULT_DYNAMIC_MODEL_PATH.is_file(),
            loaded=(
                self.ai_engine.dynamic_recognizer is not None
                and self.ai_engine.dynamic_recognizer.is_trained
            ),
            feature_count=dynamic_meta.get("input_feature_count"),
            classes=list(dynamic_meta.get("class_labels", [])),
            dataset_size=dynamic_meta.get("dataset_counts", {}).get("total_valid_samples"),
            metrics={
                "test_accuracy": dyn_eval.get("test_accuracy"),
                "macro_precision": dyn_eval.get("macro_precision"),
                "macro_recall": dyn_eval.get("macro_recall"),
                "macro_f1": dyn_eval.get("macro_f1"),
                "best_epoch": dyn_eval.get("best_epoch"),
                "best_val_loss": dyn_eval.get("best_val_loss"),
            },
            notes=(
                "Evaluated on local recorded sessions in data/dynamic/raw/. "
                "Collect multiple independent sessions per label before treating accuracy as cross-session."
            ),
            total_params=dyn_arch.get("total_params"),
            architecture_layers=dyn_layers,
            split_sizes={
                str(k): int(v)
                for k, v in dynamic_meta.get("split_counts", {}).items()
                if isinstance(v, (int, float))
            },
            training_date=dynamic_meta.get("training_timestamp"),
            per_class_metrics=self._format_per_class_metrics(dyn_eval.get("per_class")),
            confusion_matrix=dyn_confusion,
            evaluation_report_text=self._read_text_safe(DYNAMIC_REPORT_TXT_PATH),
            measured_latency_ms=latency.get("avg_dynamic_ms"),
        )

        return ModelsListResponse(models=[static_item, dynamic_item])

    def get_models_status(self) -> ModelsStatusResponse:
        return ModelsStatusResponse(
            static_ready=self.ai_engine.static_recognizer is not None,
            dynamic_ready=(
                self.ai_engine.dynamic_recognizer is not None
                and self.ai_engine.dynamic_recognizer.is_trained
            ),
            hand_landmarker_ready=self.ai_engine.hand_landmarker_available,
            static_error=self.ai_engine.static_error,
            dynamic_error=self.ai_engine.dynamic_error,
        )

    def get_settings(self) -> BackendRuntimeSettings:
        return self.ai_engine.settings

    def update_settings(
        self, next_settings: BackendRuntimeSettings
    ) -> BackendRuntimeSettings:
        self.camera_service.set_camera_index(next_settings.camera_index)
        applied = self.ai_engine.apply_settings(next_settings)
        if not self.camera_service.is_running:
            self.ai_engine.set_mode(next_settings.default_mode)
        if self.settings_path is not None:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.settings_path.with_suffix(".json.tmp")
            tmp_path.write_text(applied.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp_path, self.settings_path)
        return applied

    def get_analytics(self) -> AnalyticsResponse:
        """Compile real project analytics from datasets, models, history, and live latency."""
        ds_status = (
            self.dataset_service.get_status()
            if self.dataset_service is not None
            else None
        )
        dynamic_meta = self._read_json_safe(DEFAULT_DYNAMIC_METADATA_PATH)
        hist_summary = (
            self.history_service.get_analytics_summary()
            if self.history_service is not None
            else {
                "total_events": 0,
                "static_events": 0,
                "dynamic_events": 0,
                "mode_usage": {"AUTO": 0, "STATIC": 0, "DYNAMIC": 0},
                "prediction_distribution": [],
                "confidence_buckets": [],
                "daily_frequency": [],
            }
        )
        latency_raw = (
            self.recognition_service.get_latency_stats()
            if self.recognition_service is not None
            else {
                "sample_count": 0,
                "avg_end_to_end_ms": None,
                "static_sample_count": 0,
                "avg_static_ms": None,
                "dynamic_sample_count": 0,
                "avg_dynamic_ms": None,
                "avg_fps": None,
                "note": "Recognition service unavailable.",
            }
        )
        models = self.get_models().models
        model_metrics = [
            {
                "id": m.id,
                "name": m.name,
                "loaded": m.loaded,
                "dataset_size": m.dataset_size,
                "classes_count": len(m.classes),
                "test_accuracy": m.metrics.get("test_accuracy"),
                "macro_f1": m.metrics.get("macro_f1"),
                "training_date": m.training_date,
            }
            for m in models
        ]

        total_hist = int(hist_summary["total_events"])
        history_note = (
            f"Showing {total_hist} committed recognition events persisted locally."
            if total_hist > 0
            else "No historical recognition events were persisted prior to Phase 8.4. Genuine committed signs will accumulate here automatically from this point forward."
        )

        static_classes_count = (
            len(models[0].classes) if models and models[0].classes else 24
        )
        return AnalyticsResponse(
            generated_at=datetime.now(timezone.utc).isoformat(),
            static_dataset_samples=ds_status.static_total_samples if ds_status else 0,
            static_class_count=static_classes_count,
            dynamic_dataset_samples=ds_status.dynamic_total_samples if ds_status else 0,
            dynamic_label_counts=ds_status.dynamic_counts if ds_status else {},
            dynamic_session_counts=ds_status.dynamic_session_counts if ds_status else {},
            dynamic_sequence_stats=dynamic_meta.get("dataset_counts", {}).get(
                "sequence_length_stats", {}
            ),
            total_recognition_events=total_hist,
            static_recognition_events=int(hist_summary["static_events"]),
            dynamic_recognition_events=int(hist_summary["dynamic_events"]),
            mode_usage=dict(hist_summary["mode_usage"]),
            prediction_distribution=list(hist_summary["prediction_distribution"]),
            confidence_buckets=list(hist_summary["confidence_buckets"]),
            daily_frequency=list(hist_summary["daily_frequency"]),
            runtime_latency=AnalyticsLatencySummary(**latency_raw),
            model_metrics=model_metrics,
            history_note=history_note,
        )

    def get_overview(self) -> OverviewSummaryResponse:
        """Aggregate real backend overview counts and statuses."""
        system = self.get_system_status()
        recognition = self.recognition_service.get_status()  # type: ignore[union-attr]
        models = self.get_models().models
        ds_status = self.dataset_service.get_status()  # type: ignore[union-attr]
        ds_labels = self.dataset_service.get_labels()  # type: ignore[union-attr]
        if self.history_service is not None:
            recent_raw, total_history = self.history_service.list_entries(limit=5)
            recent_history = [HistoryEntrySchema(**item) for item in recent_raw]
        else:
            recent_history = []
            total_history = 0

        return OverviewSummaryResponse(
            system=system,
            recognition=recognition,
            models=models,
            static_dataset_samples=ds_status.static_total_samples,
            dynamic_dataset_samples=ds_status.dynamic_total_samples,
            supported_static_labels=len(ds_labels.static_classes),
            supported_dynamic_labels=len(ds_labels.recorded_dynamic_labels),
            recent_history=recent_history,
            total_history_events=total_history,
        )
