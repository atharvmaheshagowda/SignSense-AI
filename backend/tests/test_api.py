"""Tests for recognition, dataset, mode validation, and camera error handling."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np

from backend.core.config import BackendSettings
from backend.core.lifecycle import build_container
from backend.main import create_app
from backend.services.camera_service import CameraService
from src.camera import CameraError
from src.dynamic_dataset_collector import DynamicDatasetCollector


def _make_mocked_client(
    tmpdir: str,
    *,
    fail_camera_init: bool = False,
) -> tuple[TestClient, MagicMock]:
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    def fake_init(camera_index: int = 0) -> MagicMock:
        if fail_camera_init:
            raise CameraError("No webcam attached")
        return mock_cap

    def fake_read(_cap: MagicMock) -> tuple[bool, np.ndarray]:
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    mock_release = MagicMock()
    container = build_container(settings=BackendSettings(), load_models=False)
    container.camera_service = CameraService(
        camera_index=0,
        init_fn=fake_init,
        read_fn=fake_read,
        release_fn=mock_release,
    )
    container.recognition_service.camera_service = container.camera_service
    container.dataset_service.camera_service = container.camera_service
    container.system_service.camera_service = container.camera_service

    mock_detector = MagicMock()
    mock_detector.detect.return_value = []
    container.ai_engine._hand_detector = mock_detector
    container.ai_engine.dynamic_collector = DynamicDatasetCollector(
        data_dir=Path(tmpdir), max_frames=20, min_frames=2
    )

    app = create_app(container=container)
    return TestClient(app), mock_cap


class TestRecognitionAndDatasetAPI(unittest.TestCase):
    """API tests with mocked camera hardware (no physical webcam required)."""

    def test_recognition_mode_validation_and_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client, _ = _make_mocked_client(tmpdir)
            with client:
                status = client.get("/api/recognition/status")
                self.assertEqual(status.status_code, 200)
                self.assertEqual(status.json()["selected_mode"], "AUTO")
                self.assertIsNone(status.json()["current_label"])

                # Switch to STATIC
                res = client.post("/api/recognition/mode", json={"mode": "STATIC"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["selected_mode"], "STATIC")
                self.assertEqual(res.json()["active_pipeline"], "STATIC")

                # Invalid mode rejected with 422
                bad = client.post("/api/recognition/mode", json={"mode": "INVALID"})
                self.assertEqual(bad.status_code, 422)

    def test_recognition_start_conflict_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client, _ = _make_mocked_client(tmpdir)
            with client:
                start_res = client.post("/api/recognition/start")
                self.assertEqual(start_res.status_code, 200)
                self.assertTrue(start_res.json()["camera_running"])
                self.assertEqual(start_res.json()["camera_owner"], "recognition")

                # Duplicate camera start returns 409 Conflict
                dup_res = client.post("/api/recognition/start")
                self.assertEqual(dup_res.status_code, 409)

                # Dataset start while recognition owns camera also returns 409
                ds_conflict = client.post("/api/dataset/start", json={"label": "HELLO"})
                self.assertEqual(ds_conflict.status_code, 409)

                stop_res = client.post("/api/recognition/stop")
                self.assertEqual(stop_res.status_code, 200)
                self.assertFalse(stop_res.json()["camera_running"])

    def test_camera_init_error_returns_503(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client, _ = _make_mocked_client(tmpdir, fail_camera_init=True)
            with client:
                res = client.post("/api/recognition/start")
                self.assertEqual(res.status_code, 503)
                self.assertEqual(res.json()["error_code"], "camera_unavailable")

    def test_dataset_labels_and_recording_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client, _ = _make_mocked_client(tmpdir)
            with client:
                labels_res = client.get("/api/dataset/labels")
                self.assertEqual(labels_res.status_code, 200)
                self.assertEqual(len(labels_res.json()["static_classes"]), 24)
                self.assertIn("NO_SIGN", labels_res.json()["dynamic_preset_labels"])

                # Invalid label rejected (400) and camera released
                bad_start = client.post("/api/dataset/start", json={"label": "../bad"})
                self.assertEqual(bad_start.status_code, 400)
                self.assertFalse(client.get("/api/recognition/status").json()["camera_running"])

                # Start valid recording then stop with 0 frames -> 400 incomplete
                ok_start = client.post("/api/dataset/start", json={"label": "HELLO"})
                self.assertEqual(ok_start.status_code, 200)
                self.assertTrue(ok_start.json()["recording"])

                incomplete_stop = client.post("/api/dataset/stop")
                self.assertEqual(incomplete_stop.status_code, 400)
                self.assertFalse(client.get("/api/recognition/status").json()["camera_running"])


if __name__ == "__main__":
    unittest.main()
