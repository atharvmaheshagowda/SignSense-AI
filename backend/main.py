"""FastAPI application entry point for SignSense AI backend."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.routes import dataset, health, history, models, recognition, settings
from backend.api.websocket import recognition as ws_recognition
from backend.core.config import BackendSettings
from backend.core.lifecycle import BackendContainer, lifespan
from backend.schemas.common import ErrorResponse
from backend.services.camera_service import CameraConflictError
from backend.services.training_service import TrainingConflictError
from src.camera import CameraError
from src.dynamic_dataset_collector import DynamicDatasetError
from src.hand_detector import HandDetectorError

logger = logging.getLogger("signsense.backend.app")


def create_app(
    backend_settings: BackendSettings | None = None,
    container: BackendContainer | None = None,
) -> FastAPI:
    """Create and configure the local SignSense AI FastAPI application."""
    cfg = backend_settings or BackendSettings()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Offline-first local FastAPI bridge for SignSense AI.",
        lifespan=lifespan,
    )
    if container is not None:
        app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(CameraConflictError)
    async def handle_camera_conflict(
        _request: Request, exc: CameraConflictError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=ErrorResponse(
                detail=str(exc), error_code="camera_conflict"
            ).model_dump(),
        )

    @app.exception_handler(TrainingConflictError)
    async def handle_training_conflict(
        _request: Request, exc: TrainingConflictError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=ErrorResponse(
                detail=str(exc), error_code="training_conflict"
            ).model_dump(),
        )

    @app.exception_handler(CameraError)
    async def handle_camera_error(
        _request: Request, exc: CameraError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                detail=str(exc), error_code="camera_unavailable"
            ).model_dump(),
        )

    @app.exception_handler(HandDetectorError)
    async def handle_detector_error(
        _request: Request, exc: HandDetectorError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                detail=str(exc), error_code="hand_detector_unavailable"
            ).model_dump(),
        )

    @app.exception_handler(DynamicDatasetError)
    async def handle_dataset_error(
        _request: Request, exc: DynamicDatasetError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                detail=str(exc), error_code="dataset_error"
            ).model_dump(),
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(
        _request: Request, exc: ValueError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                detail=str(exc), error_code="invalid_request"
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled backend exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                detail="Internal backend error.",
                error_code="internal_error",
            ).model_dump(),
        )

    app.include_router(health.router)
    app.include_router(recognition.router)
    app.include_router(dataset.router)
    app.include_router(models.router)
    app.include_router(history.router)
    app.include_router(settings.router)
    app.include_router(ws_recognition.router)

    return app


app = create_app()

if __name__ == "__main__":
    cfg = BackendSettings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )
