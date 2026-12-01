"""Shared API response and error schemas."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    """Consistent error envelope returned by centralized exception handlers."""

    detail: str
    error_code: str = "backend_error"
    context: Optional[dict[str, Any]] = None


class ActionResponse(BaseModel):
    """Standard response for state-changing control endpoints."""

    ok: bool
    message: str
