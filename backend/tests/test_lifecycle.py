"""Tests for backend lifespan cleanup, CameraService recovery, and WebSocket."""

import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np

from backend.core.config import BackendSettings
from backend.core.lifecycle import build_container
from backend.main import create_app
from backend.services.camera_service import CameraService
from src.camera import CameraError


class TestLifecycleAndWebSocket(unittest.TestCase):
    """Verify lifespan startup/shutdown, camera recovery, and WebSocket lifecycle."""

    def test_websocket_connect_status_ping_and_disconnect(self) -> None:
        container = build_container(settings=BackendSettings(), load_models=False)
        container.ai_engine._hand_detector = MagicMock()
        app = create_app(container=container)

        with TestClient(app) as client:
            with client.websocket_connect("/ws/recognition") as ws:
                ev1 = ws.receive_json()
                ev2 = ws.receive_json()
                ev3 = ws.receive_json()
                ev4 = ws.receive_json()

                self.assertEqual(ev1["type"], "connection_status")
                self.assertTrue(ev1["payload"]["connected"])
                self.assertTrue(ev1["payload"]["streaming_enabled"])
                self.assertEqual(ev2["type"], "camera_status")
                self.assertEqual(ev3["type"], "recognition_mode")
                self.assertEqual(ev4["type"], "recognition_update")

                sys_status = client.get("/api/system/status").json()
                self.assertEqual(sys_status["active_websocket_clients"], 1)

                ws.send_text("ping")
                pong = ws.receive_json()
                self.assertEqual(pong["type"], "connection_status")
                self.assertTrue(pong["payload"]["pong"])

            # After disconnect, active count returns to 0
            sys_after = client.get("/api/system/status").json()
            self.assertEqual(sys_after["active_websocket_clients"], 0)

    def test_lifespan_shutdown_releases_camera_and_speech(self) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_release = MagicMock()

        container = build_container(settings=BackendSettings(), load_models=False)
        container.camera_service = CameraService(
            init_fn=lambda camera_index=0: mock_cap,
            read_fn=lambda _c: (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            release_fn=mock_release,
        )
        container.recognition_service.camera_service = container.camera_service
        container.dataset_service.camera_service = container.camera_service
        container.system_service.camera_service = container.camera_service
        mock_detector = MagicMock()
        container.ai_engine._hand_detector = mock_detector

        app = create_app(container=container)
        with TestClient(app) as client:
            res = client.post("/api/recognition/start")
            self.assertEqual(res.status_code, 200)
            self.assertTrue(container.camera_service.is_running)

        # Exiting TestClient triggers lifespan shutdown -> releases camera & detector
        mock_release.assert_called_with(mock_cap)
        mock_detector.close.assert_called_once()

    def test_camera_service_disconnect_and_recovery(self) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        reads = [(False, None), (True, np.zeros((480, 640, 3), dtype=np.uint8))]
        mock_release = MagicMock()

        cam = CameraService(
            init_fn=lambda camera_index=0: mock_cap,
            read_fn=lambda _c: reads.pop(0),
            release_fn=mock_release,
        )
        cam.start("recognition")
        with self.assertRaises(CameraError):
            cam.read()
        self.assertFalse(cam.is_running)
        mock_release.assert_called_once_with(mock_cap)

        # Recovery works on next start
        cam.start("recognition")
        ok, frame = cam.read()
        self.assertTrue(ok)
        self.assertIsNotNone(frame)
        cam.stop("recognition")


if __name__ == "__main__":
    unittest.main()
