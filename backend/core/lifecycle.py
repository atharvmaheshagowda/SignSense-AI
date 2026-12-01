"""Application lifespan container and resource cleanup."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from typing import AsyncIterator

from fastapi import FastAPI

from backend.api.websocket.recognition import ConnectionManager
from backend.core.config import BackendSettings, PROJECT_ROOT, configure_logging
from backend.services.ai_engine import AIEngine
from backend.services.camera_service import CameraService
from backend.services.dataset_service import DatasetService
from backend.services.history_service import HistoryService
from backend.services.recognition_service import RecognitionService
from backend.services.speech_service import SpeechService
from backend.services.system_service import SystemService, load_persisted_settings
from backend.services.training_service import TrainingService


@dataclass
class BackendContainer:
    """Holds all singleton backend services for the FastAPI application."""

    settings: BackendSettings
    logger: logging.Logger
    ws_manager: ConnectionManager
    camera_service: CameraService
    speech_service: SpeechService
    ai_engine: AIEngine
    history_service: HistoryService
    recognition_service: RecognitionService
    dataset_service: DatasetService
    training_service: TrainingService
    system_service: SystemService

    def shutdown(self) -> None:
        self.logger.info("Shutting down SignSense AI backend services...")
        try:
            self.dataset_service.cancel_if_active()
        except Exception as exc:
            self.logger.warning("Dataset cleanup warning: %s", exc)
        try:
            if self.camera_service.owner == "recognition":
                self.recognition_service.stop()
            else:
                self.camera_service.stop()
        except Exception as exc:
            self.logger.warning("Camera cleanup warning: %s", exc)
        self.ai_engine.shutdown()
        self.logger.info("SignSense AI backend shutdown complete.")


def build_container(
    settings: BackendSettings | None = None,
    load_models: bool = True,
) -> BackendContainer:
    """Construct wired backend services with local runtime persistence."""
    if settings is None:
        cfg = BackendSettings(runtime_dir=PROJECT_ROOT / "data" / "runtime")
    else:
        cfg = settings

    settings_path = cfg.runtime_dir / "settings.json" if cfg.runtime_dir else None
    history_path = (
        cfg.runtime_dir / "recognition_history.json" if cfg.runtime_dir else None
    )

    logger = configure_logging(cfg.log_level)
    ws_manager = ConnectionManager()
    persisted_runtime = load_persisted_settings(
        settings_path,
        fallback_camera_index=cfg.camera_index,
    )
    camera_service = CameraService(camera_index=persisted_runtime.camera_index)
    speech_service = SpeechService()
    ai_engine = AIEngine(
        speech_service=speech_service,
        settings=persisted_runtime,
        load_models=load_models,
    )
    history_service = HistoryService(storage_path=history_path)
    recognition_service = RecognitionService(
        ai_engine=ai_engine,
        camera_service=camera_service,
        history_service=history_service,
    )
    dataset_service = DatasetService(
        ai_engine=ai_engine, camera_service=camera_service
    )
    training_service = TrainingService(
        on_model_updated=ai_engine.reload_dynamic_model
    )
    system_service = SystemService(
        settings=cfg,
        ai_engine=ai_engine,
        camera_service=camera_service,
        ws_count_fn=lambda: ws_manager.active_count,
        recognition_service=recognition_service,
        dataset_service=dataset_service,
        history_service=history_service,
        settings_path=settings_path,
    )
    return BackendContainer(
        settings=cfg,
        logger=logger,
        ws_manager=ws_manager,
        camera_service=camera_service,
        speech_service=speech_service,
        ai_engine=ai_engine,
        history_service=history_service,
        recognition_service=recognition_service,
        dataset_service=dataset_service,
        training_service=training_service,
        system_service=system_service,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize backend services on startup and release resources on shutdown."""
    container: BackendContainer
    if hasattr(app.state, "container") and app.state.container is not None:
        container = app.state.container
    else:
        container = build_container()
        app.state.container = container

    container.recognition_service.set_broadcaster(
        asyncio.get_running_loop(),
        container.ws_manager,
    )
    container.logger.info(
        "SignSense AI backend started on http://%s:%d",
        container.settings.host,
        container.settings.port,
    )
    try:
        yield
    finally:
        container.recognition_service.set_broadcaster(None, None)
        container.shutdown()
