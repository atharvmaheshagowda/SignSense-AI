"""Model metadata, readiness, and managed background training endpoints."""

from __future__ import annotations

from typing import Optional

import anyio
from fastapi import APIRouter, Body, Request

from backend.schemas.system import (
    DynamicTrainRequest,
    ModelsListResponse,
    ModelsStatusResponse,
    TrainingJobStatusResponse,
)

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("", response_model=ModelsListResponse)
async def list_models(request: Request) -> ModelsListResponse:
    """Return metadata and readiness for static SVM and dynamic LSTM models."""
    return await anyio.to_thread.run_sync(
        request.app.state.container.system_service.get_models
    )


@router.get("/status", response_model=ModelsStatusResponse)
async def get_models_status(request: Request) -> ModelsStatusResponse:
    """Return quick readiness flags and load errors for local models."""
    return request.app.state.container.system_service.get_models_status()


@router.get("/train/status", response_model=TrainingJobStatusResponse)
async def get_training_status(request: Request) -> TrainingJobStatusResponse:
    """Return current dynamic LSTM training job state and captured logs."""
    return TrainingJobStatusResponse(
        **request.app.state.container.training_service.get_status()
    )


@router.post("/train/dynamic", response_model=TrainingJobStatusResponse)
async def start_dynamic_training(
    request: Request,
    body: Optional[DynamicTrainRequest] = Body(default=None),
) -> TrainingJobStatusResponse:
    """Start managed background training for the dynamic LSTM model."""
    params = body or DynamicTrainRequest()
    status = request.app.state.container.training_service.start_dynamic_training(
        epochs=params.epochs,
        batch_size=params.batch_size,
    )
    return TrainingJobStatusResponse(**status)
