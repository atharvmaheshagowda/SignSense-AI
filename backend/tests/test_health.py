"""Tests for health, system status, models, and settings endpoints."""

import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from backend.core.config import BackendSettings
from backend.core.lifecycle import build_container
from backend.main import create_app


def _make_test_client() -> TestClient:
    container = build_container(settings=BackendSettings(), load_models=False)
    container.ai_engine._hand_detector = MagicMock()
    app = create_app(container=container)
    return TestClient(app)


class TestHealthAndSystemEndpoints(unittest.TestCase):
    """Verify /api/health, /api/system/status, /api/models, and /api/settings."""

    def test_health_and_system_status(self) -> None:
        with _make_test_client() as client:
            res = client.get("/api/health")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["service"], "SignSense AI Backend")

            sys_res = client.get("/api/system/status")
            self.assertEqual(sys_res.status_code, 200)
            sys_body = sys_res.json()
            self.assertTrue(sys_body["offline_only"])
            self.assertIn("camera", sys_body)
            self.assertIn("hand_detector", sys_body)
            self.assertIn("static_model", sys_body)
            self.assertIn("dynamic_model", sys_body)
            self.assertIn("speech_engine", sys_body)

    def test_models_and_settings_validation(self) -> None:
        with _make_test_client() as client:
            models_res = client.get("/api/models")
            self.assertEqual(models_res.status_code, 200)
            self.assertEqual(len(models_res.json()["models"]), 2)

            status_res = client.get("/api/models/status")
            self.assertEqual(status_res.status_code, 200)
            self.assertIn("hand_landmarker_ready", status_res.json())

            get_set = client.get("/api/settings")
            self.assertEqual(get_set.status_code, 200)
            payload = get_set.json()
            payload["static_confidence_threshold"] = 0.75

            put_set = client.put("/api/settings", json=payload)
            self.assertEqual(put_set.status_code, 200)
            self.assertAlmostEqual(
                put_set.json()["static_confidence_threshold"], 0.75
            )

            # Out-of-range confidence threshold rejected with 422
            payload["static_confidence_threshold"] = 1.5
            bad_put = client.put("/api/settings", json=payload)
            self.assertEqual(bad_put.status_code, 422)


if __name__ == "__main__":
    unittest.main()
