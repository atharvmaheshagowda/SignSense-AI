"""Persisted local recognition history endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schemas.system import HistoryEntrySchema, HistoryListResponse

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=HistoryListResponse)
async def list_history(
    request: Request,
    sign: Optional[str] = Query(default=None, max_length=64),
    pipeline: Optional[Literal["STATIC", "DYNAMIC"]] = Query(default=None),
    date: Optional[str] = Query(default=None, max_length=16),
    limit: Optional[int] = Query(default=200, ge=1, le=2000),
) -> HistoryListResponse:
    """Return persisted committed recognition events with optional filters."""
    entries, total = request.app.state.container.history_service.list_entries(
        sign=sign,
        pipeline=pipeline,
        date=date,
        limit=limit,
    )
    return HistoryListResponse(
        total=total,
        filtered_count=len(entries),
        entries=[HistoryEntrySchema(**item) for item in entries],
    )


@router.delete("/{entry_id}")
async def delete_history_entry(entry_id: str, request: Request) -> dict[str, Any]:
    """Delete a single persisted history entry by ID."""
    removed = request.app.state.container.history_service.delete_entry(entry_id)
    if not removed:
        raise HTTPException(status_code=404, detail="History entry not found.")
    return {"deleted": True, "id": entry_id}


@router.delete("")
async def clear_history(request: Request) -> dict[str, Any]:
    """Clear all persisted local recognition history entries."""
    cleared = request.app.state.container.history_service.clear_entries()
    return {"cleared": cleared}
