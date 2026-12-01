"""Runtime settings endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas.system import BackendRuntimeSettings

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("", response_model=BackendRuntimeSettings)
async def get_settings(request: Request) -> BackendRuntimeSettings:
    """Return active runtime thresholds and engine configuration."""
    return request.app.state.container.system_service.get_settings()


@router.put("", response_model=BackendRuntimeSettings)
async def update_settings(
    body: BackendRuntimeSettings, request: Request
) -> BackendRuntimeSettings:
    """Validate and apply updated runtime settings to the local AI engine."""
    return request.app.state.container.system_service.update_settings(body)
