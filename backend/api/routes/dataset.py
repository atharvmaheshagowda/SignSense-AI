"""Dynamic dataset status, live preview stream, and recording endpoints."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.schemas.recognition import (
    DatasetLabelsResponse,
    DatasetStartRequest,
    DatasetStatusResponse,
)

router = APIRouter(prefix="/api/dataset", tags=["dataset"])


@router.get("/status", response_model=DatasetStatusResponse)
async def get_dataset_status(
    request: Request, refresh: bool = False
) -> DatasetStatusResponse:
    """Return dynamic and static dataset counts and active recording state."""
    return await anyio.to_thread.run_sync(
        lambda: request.app.state.container.dataset_service.get_status(
            refresh=refresh
        )
    )


@router.get("/labels", response_model=DatasetLabelsResponse)
async def get_dataset_labels(request: Request) -> DatasetLabelsResponse:
    """Return supported static classes and dynamic preset/recorded labels."""
    return await anyio.to_thread.run_sync(
        request.app.state.container.dataset_service.get_labels
    )


@router.post("/camera/start", response_model=DatasetStatusResponse)
async def start_dataset_camera(request: Request) -> DatasetStatusResponse:
    """Open webcam exclusively for persistent Dataset preview & multiple recordings."""
    container = request.app.state.container
    return await anyio.to_thread.run_sync(container.dataset_service.start_camera)


@router.post("/camera/stop", response_model=DatasetStatusResponse)
async def stop_dataset_camera(request: Request) -> DatasetStatusResponse:
    """Release Dataset webcam ownership cleanly."""
    container = request.app.state.container
    return await anyio.to_thread.run_sync(container.dataset_service.stop_camera)


@router.post("/start", response_model=DatasetStatusResponse)
async def start_dataset_recording(
    body: DatasetStartRequest, request: Request
) -> DatasetStatusResponse:
    """Acquire the webcam if needed and start recording a dynamic sign sample."""
    container = request.app.state.container
    return await anyio.to_thread.run_sync(
        lambda: container.dataset_service.start_recording(
            body.label,
            keep_camera_open=body.keep_camera_open,
        )
    )


@router.post("/stop", response_model=DatasetStatusResponse)
async def stop_dataset_recording(request: Request) -> DatasetStatusResponse:
    """Stop dynamic recording, validate sequence, save JSON, and release webcam."""
    container = request.app.state.container
    return await anyio.to_thread.run_sync(container.dataset_service.stop_recording)


@router.get("/stream")
async def stream_dataset_preview(request: Request) -> StreamingResponse:
    """Stream reduced-resolution MJPEG frames while dataset recording owns the webcam."""
    service = request.app.state.container.dataset_service
    if not service.is_dataset_active:
        raise HTTPException(
            status_code=409,
            detail="Dataset recording camera is not active.",
        )

    async def frame_generator() -> AsyncIterator[bytes]:
        last_seq = -1
        try:
            while service.is_dataset_active:
                if await request.is_disconnected():
                    break
                seq, jpeg = await anyio.to_thread.run_sync(
                    service.wait_for_preview_frame,
                    last_seq,
                    0.4,
                )
                last_seq = seq
                if not service.is_dataset_active:
                    break
                if jpeg is not None:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpeg + b"\r\n"
        except (asyncio.CancelledError, GeneratorExit):
            return

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )
