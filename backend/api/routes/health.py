"""Health, system status, camera discovery, analytics, and overview endpoints."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Request

from backend.schemas.system import (
    AnalyticsResponse,
    CameraListResponse,
    HealthResponse,
    OverviewSummaryResponse,
    SystemStatusResponse,
)

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def get_health(request: Request) -> HealthResponse:
    """Return basic service health status."""
    return request.app.state.container.system_service.get_health()


@router.get("/system/status", response_model=SystemStatusResponse)
async def get_system_status(request: Request) -> SystemStatusResponse:
    """Return local component availability and readiness."""
    return await anyio.to_thread.run_sync(
        request.app.state.container.system_service.get_system_status
    )


@router.get("/system/cameras", response_model=CameraListResponse)
async def list_cameras(request: Request) -> CameraListResponse:
    """Probe available local camera device indices safely when idle."""
    cam_svc = request.app.state.container.camera_service
    indices = await anyio.to_thread.run_sync(cam_svc.list_available_indices)
    return CameraListResponse(
        selected_index=cam_svc.camera_index,
        available_indices=indices,
    )


@router.get("/overview", response_model=OverviewSummaryResponse)
async def get_overview_summary(request: Request) -> OverviewSummaryResponse:
    """Return consolidated real backend overview metrics."""
    return await anyio.to_thread.run_sync(
        request.app.state.container.system_service.get_overview
    )


@router.get("/analytics", response_model=AnalyticsResponse)
async def get_analytics_summary(request: Request) -> AnalyticsResponse:
    """Return genuine project analytics compiled from datasets, models, history, and latency."""
    return await anyio.to_thread.run_sync(
        request.app.state.container.system_service.get_analytics
    )
