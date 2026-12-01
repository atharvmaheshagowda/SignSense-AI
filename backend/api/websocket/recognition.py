"""WebSocket connection manager and lifecycle status endpoint."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any, List

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.schemas.recognition import WebSocketEvent, WebSocketEventType

router = APIRouter(tags=["websocket"])
logger = logging.getLogger("signsense.backend.ws")


def make_ws_event(event_type: WebSocketEventType, payload: dict[str, Any]) -> dict[str, Any]:
    """Create a validated WebSocket event dictionary."""
    event = WebSocketEvent(
        type=event_type,
        timestamp=datetime.now(timezone.utc).isoformat(),
        payload=payload,
    )
    return event.model_dump()


class ConnectionManager:
    """Manages active WebSocket clients for status and recognition events."""

    def __init__(self) -> None:
        self._connections: List[WebSocket] = []

    @property
    def active_count(self) -> int:
        return len(self._connections)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.append(websocket)
        logger.info("WebSocket client connected (total=%d)", len(self._connections))

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self._connections:
            self._connections.remove(websocket)
        logger.info("WebSocket client disconnected (total=%d)", len(self._connections))

    async def send_event(
        self,
        websocket: WebSocket,
        event_type: WebSocketEventType,
        payload: dict[str, Any],
    ) -> None:
        await websocket.send_json(make_ws_event(event_type, payload))

    async def broadcast(
        self,
        event_type: WebSocketEventType,
        payload: dict[str, Any],
    ) -> None:
        message = make_ws_event(event_type, payload)
        stale: List[WebSocket] = []
        for conn in list(self._connections):
            try:
                await conn.send_json(message)
            except Exception:
                stale.append(conn)
        for conn in stale:
            self.disconnect(conn)


@router.websocket("/ws/recognition")
async def recognition_websocket(websocket: WebSocket) -> None:
    """WebSocket lifecycle & real-time recognition event channel."""
    container = websocket.app.state.container
    manager: ConnectionManager = container.ws_manager
    await manager.connect(websocket)

    try:
        status = container.recognition_service.get_status()
        await manager.send_event(
            websocket,
            "connection_status",
            {"connected": True, "phase": "8.3", "streaming_enabled": True},
        )
        await manager.send_event(
            websocket,
            "camera_status",
            {"running": status.camera_running, "owner": status.camera_owner},
        )
        await manager.send_event(
            websocket,
            "recognition_mode",
            {
                "selected_mode": status.selected_mode.value,
                "active_pipeline": status.active_pipeline,
            },
        )
        await manager.send_event(
            websocket,
            "recognition_update",
            status.model_dump(mode="json"),
        )

        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "status":
                latest = container.recognition_service.get_status()
                await manager.send_event(
                    websocket,
                    "camera_status",
                    {"running": latest.camera_running, "owner": latest.camera_owner},
                )
                await manager.send_event(
                    websocket,
                    "recognition_update",
                    latest.model_dump(mode="json"),
                )
            elif msg.strip().lower() == "ping":
                await manager.send_event(
                    websocket,
                    "connection_status",
                    {"connected": True, "pong": True},
                )
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as exc:
        logger.warning("WebSocket session ended with error: %s", exc)
        manager.disconnect(websocket)
