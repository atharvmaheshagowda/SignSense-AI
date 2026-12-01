"""Recognition lifecycle, MJPEG preview stream, mode switching, sentence, and speech endpoints."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Optional

import anyio
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.schemas.recognition import (
    ModeUpdateRequest,
    RecognitionStatusResponse,
    SentenceAddRequest,
    SpeechSpeakRequest,
)
from backend.schemas.system import SpeechStatusResponse

router = APIRouter(prefix="/api/recognition", tags=["recognition"])


@router.get("/status", response_model=RecognitionStatusResponse)
async def get_recognition_status(request: Request) -> RecognitionStatusResponse:
    """Return current recognition status, active mode, and latest real output."""
    return await anyio.to_thread.run_sync(
        request.app.state.container.recognition_service.get_status
    )


@router.post("/start", response_model=RecognitionStatusResponse)
async def start_recognition(request: Request) -> RecognitionStatusResponse:
    """Open the webcam exclusively for recognition and start the worker thread."""
    container = request.app.state.container
    status = await anyio.to_thread.run_sync(container.recognition_service.start)
    await container.ws_manager.broadcast(
        "camera_status",
        {"running": status.camera_running, "owner": status.camera_owner},
    )
    await container.ws_manager.broadcast(
        "recognition_update",
        status.model_dump(mode="json"),
    )
    return status


@router.post("/stop", response_model=RecognitionStatusResponse)
async def stop_recognition(request: Request) -> RecognitionStatusResponse:
    """Stop the recognition worker and release the webcam."""
    container = request.app.state.container
    status = await anyio.to_thread.run_sync(container.recognition_service.stop)
    await container.ws_manager.broadcast(
        "camera_status",
        {"running": status.camera_running, "owner": status.camera_owner},
    )
    await container.ws_manager.broadcast(
        "recognition_update",
        status.model_dump(mode="json"),
    )
    return status


@router.post("/mode", response_model=RecognitionStatusResponse)
async def set_recognition_mode(
    body: ModeUpdateRequest, request: Request
) -> RecognitionStatusResponse:
    """Switch recognition mode between AUTO, STATIC, and DYNAMIC."""
    container = request.app.state.container
    status = container.recognition_service.set_mode(body.mode)
    await container.ws_manager.broadcast(
        "recognition_mode",
        {
            "selected_mode": status.selected_mode.value,
            "active_pipeline": status.active_pipeline,
        },
    )
    return status


@router.get("/stream")
async def stream_recognition_preview(request: Request) -> StreamingResponse:
    """Stream reduced-resolution MJPEG frames from the single active camera owner."""
    service = request.app.state.container.recognition_service
    if not service.is_recognition_active:
        raise HTTPException(
            status_code=409,
            detail="Recognition camera is not active. Start recognition before streaming.",
        )

    async def frame_generator() -> AsyncIterator[bytes]:
        last_seq = -1
        try:
            while service.is_recognition_active:
                if await request.is_disconnected():
                    break
                seq, jpeg = await anyio.to_thread.run_sync(
                    service.wait_for_preview_frame,
                    last_seq,
                    0.4,
                )
                last_seq = seq
                if not service.is_recognition_active:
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


@router.post("/sentence/add", response_model=RecognitionStatusResponse)
async def add_sentence_sign(
    request: Request,
    body: Optional[SentenceAddRequest] = Body(default=None),
) -> RecognitionStatusResponse:
    """Append the current or supplied sign to the active sentence."""
    sign = body.sign if body is not None else None
    return request.app.state.container.recognition_service.add_sentence_sign(sign)


@router.post("/sentence/backspace", response_model=RecognitionStatusResponse)
async def backspace_sentence(request: Request) -> RecognitionStatusResponse:
    """Remove the last character or word from the active sentence."""
    return request.app.state.container.recognition_service.backspace_sentence()


@router.post("/sentence/undo", response_model=RecognitionStatusResponse)
async def undo_sentence(request: Request) -> RecognitionStatusResponse:
    """Undo the last sentence change."""
    return request.app.state.container.recognition_service.undo_sentence()


@router.post("/sentence/space", response_model=RecognitionStatusResponse)
async def insert_sentence_space(request: Request) -> RecognitionStatusResponse:
    """Insert a space in the active sentence."""
    return request.app.state.container.recognition_service.insert_sentence_space()


@router.post("/sentence/clear", response_model=RecognitionStatusResponse)
async def clear_sentence(request: Request) -> RecognitionStatusResponse:
    """Clear the active sentence."""
    return request.app.state.container.recognition_service.clear_sentence()


@router.post("/speech/speak")
async def speak_sentence(
    request: Request,
    body: Optional[SpeechSpeakRequest] = Body(default=None),
) -> dict[str, Any]:
    """Speak the current sentence or supplied text via offline TTS."""
    text = body.text if body is not None else None
    interrupt = body.interrupt if body is not None else True
    return request.app.state.container.recognition_service.speak_sentence(
        text=text,
        interrupt=interrupt,
    )


@router.get("/speech/status", response_model=SpeechStatusResponse)
async def get_speech_status(request: Request) -> SpeechStatusResponse:
    """Return offline speech synthesizer readiness, status, and speech rate."""
    return SpeechStatusResponse(
        **request.app.state.container.recognition_service.get_speech_status()
    )


@router.post("/speech/stop")
async def stop_speech(request: Request) -> dict[str, Any]:
    """Stop active offline speech synthesis."""
    return request.app.state.container.recognition_service.stop_speech()
