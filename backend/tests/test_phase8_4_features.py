"""Phase 8.4 comprehensive tests covering dataset, speech, training, history, analytics, settings, and overview."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np

from backend.core.config import BackendSettings
from backend.core.lifecycle import BackendContainer, build_container
from backend.main import create_app
from backend.services.history_service import HistoryService
from backend.services.training_service import TrainingService
from src.dynamic_dataset_collector import DynamicDatasetCollector
from src.hand_detector import DetectedHand


def _sample_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [
        (0.20 + (i % 5) * 0.04 + offset, 0.25 + (i // 5) * 0.05, 0.0)
        for i in range(21)
    ]


def _setup_container(
    tmpdir: str,
    *,
    with_hand: bool = True,
) -> tuple[BackendContainer, MagicMock]:
    runtime_dir = Path(tmpdir) / "runtime"
    dataset_dir = Path(tmpdir) / "dynamic_raw"
    cfg = BackendSettings(runtime_dir=runtime_dir)
    container = build_container(settings=cfg, load_models=False)

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    mock_cap.read.return_value = (True, frame)
    container.camera_service._init_fn = lambda camera_index=0: mock_cap

    detector = MagicMock()
    detector.detect.return_value = (
        [DetectedHand(landmarks=_sample_landmarks(), handedness="Right")]
        if with_hand
        else []
    )
    container.ai_engine._hand_detector = detector
    container.ai_engine.dynamic_collector = DynamicDatasetCollector(
        data_dir=dataset_dir, max_frames=30, min_frames=2
    )
    container.ai_engine.speech_service.speak = MagicMock(return_value=True)  # type: ignore[method-assign]
    container.ai_engine.speech_service.stop = MagicMock()  # type: ignore[method-assign]
    return container, mock_cap


class TestPhase84FullApplication(unittest.TestCase):
    """End-to-end tests for all Phase 8.4 backend services and API routes."""

    def test_dataset_recording_lifecycle_sample_count_and_camera_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _ = _setup_container(tmpdir, with_hand=True)
            app = create_app(container=container)

            with TestClient(app) as client:
                # Start recording dynamic sequence for WAVE
                start_res = client.post("/api/dataset/start", json={"label": "WAVE"})
                self.assertEqual(start_res.status_code, 200)
                self.assertTrue(start_res.json()["recording"])
                self.assertEqual(start_res.json()["camera_owner"], "dataset")

                # Recognition start must be blocked with 409 Conflict while dataset owns camera
                conflict = client.post("/api/recognition/start")
                self.assertEqual(conflict.status_code, 409)

                # Wait briefly so background worker captures >= 2 valid hand frames
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/dataset/status").json()
                    if st["frames_captured"] >= 2:
                        break
                    time.sleep(0.02)

                stop_res = client.post("/api/dataset/stop")
                self.assertEqual(stop_res.status_code, 200)
                body = stop_res.json()
                self.assertFalse(body["recording"])
                self.assertEqual(body["dynamic_counts"].get("WAVE"), 1)
                self.assertEqual(body["dynamic_session_counts"].get("WAVE"), 1)
                self.assertIsNotNone(body["last_saved_path"])
                self.assertTrue(Path(body["last_saved_path"]).is_file())

                labels = client.get("/api/dataset/labels").json()
                self.assertIn("WAVE", labels["recorded_dynamic_labels"])

                # Invalid label rejected with 400
                bad_lbl = client.post("/api/dataset/start", json={"label": "!!!"})
                self.assertEqual(bad_lbl.status_code, 400)

    def test_dataset_insufficient_frames_rejected_and_releases_camera(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _ = _setup_container(tmpdir, with_hand=False)
            app = create_app(container=container)

            with TestClient(app) as client:
                start_res = client.post("/api/dataset/start", json={"label": "HELLO"})
                self.assertEqual(start_res.status_code, 200)
                stop_res = client.post("/api/dataset/stop")
                self.assertEqual(stop_res.status_code, 400)

                status = client.get("/api/dataset/status").json()
                self.assertFalse(status["recording"])
                self.assertIsNone(status["camera_owner"])
                self.assertEqual(status["dynamic_total_samples"], 0)

    def test_speech_start_stop_and_status_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _ = _setup_container(tmpdir)
            app = create_app(container=container)

            with TestClient(app) as client:
                st = client.get("/api/recognition/speech/status")
                self.assertEqual(st.status_code, 200)
                self.assertTrue(st.json()["available"])

                spk = client.post(
                    "/api/recognition/speech/speak",
                    json={"text": "HELLO THANK YOU", "interrupt": True},
                )
                self.assertEqual(spk.status_code, 200)
                self.assertTrue(spk.json()["spoken"])
                container.ai_engine.speech_service.speak.assert_called_with(
                    "HELLO THANK YOU", interrupt=True
                )

                stp = client.post("/api/recognition/speech/stop")
                self.assertEqual(stp.status_code, 200)
                self.assertTrue(stp.json()["stopped"])
                container.ai_engine.speech_service.stop.assert_called()

    def test_model_metadata_and_training_success_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _ = _setup_container(tmpdir)
            model_out = Path(tmpdir) / "models" / "dynamic_sign_model.keras"
            meta_out = Path(tmpdir) / "models" / "dynamic_sign_metadata.json"
            reports_dir = Path(tmpdir) / "reports"
            model_out.parent.mkdir(parents=True, exist_ok=True)
            model_out.write_bytes(b"OLD_MODEL")
            meta_out.write_text('{"old": true}', encoding="utf-8")

            reloaded_flag = {"called": False}
            gate = threading.Event()

            def fake_runner(cmd: list[str], on_line) -> int:
                on_line("Epoch 1/2 - loss: 0.40")
                gate.wait(timeout=2.0)
                m_idx = cmd.index("--model-out") + 1
                md_idx = cmd.index("--metadata-out") + 1
                Path(cmd[m_idx]).write_bytes(b"NEW_VALID_MODEL")
                Path(cmd[md_idx]).write_text(
                    json.dumps(
                        {
                            "class_labels": ["HELLO", "NO_SIGN"],
                            "evaluation_metrics": {
                                "test_accuracy": 0.95,
                                "macro_f1": 0.94,
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                on_line("Training complete")
                return 0

            def fake_validator(_m: Path, md_path: Path) -> dict:
                return json.loads(md_path.read_text(encoding="utf-8"))

            container.training_service = TrainingService(
                model_output_path=model_out,
                metadata_output_path=meta_out,
                reports_dir=reports_dir,
                on_model_updated=lambda: reloaded_flag.__setitem__("called", True),
                runner_fn=fake_runner,
                validator_fn=fake_validator,
            )
            app = create_app(container=container)

            with TestClient(app) as client:
                models_res = client.get("/api/models")
                self.assertEqual(models_res.status_code, 200)
                self.assertEqual(len(models_res.json()["models"]), 2)

                # Start training
                start = client.post(
                    "/api/models/train/dynamic", json={"epochs": 10, "batch_size": 4}
                )
                self.assertEqual(start.status_code, 200)
                self.assertIn(start.json()["status"], ("running", "validating", "succeeded"))

                # Simultaneous training blocked with 409
                dup = client.post("/api/models/train/dynamic", json={"epochs": 10, "batch_size": 4})
                self.assertEqual(dup.status_code, 409)

                gate.set()
                deadline = time.perf_counter() + 2.0
                final_status = None
                while time.perf_counter() < deadline:
                    st = client.get("/api/models/train/status").json()
                    if st["status"] == "succeeded":
                        final_status = st
                        break
                    time.sleep(0.02)

                self.assertIsNotNone(final_status)
                self.assertTrue(final_status["validation_passed"])
                self.assertEqual(model_out.read_bytes(), b"NEW_VALID_MODEL")
                self.assertTrue(reloaded_flag["called"])

    def test_training_failure_preserves_working_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _ = _setup_container(tmpdir)
            model_out = Path(tmpdir) / "models" / "dynamic_sign_model.keras"
            meta_out = Path(tmpdir) / "models" / "dynamic_sign_metadata.json"
            model_out.parent.mkdir(parents=True, exist_ok=True)
            model_out.write_bytes(b"STABLE_WORKING_MODEL")
            meta_out.write_text('{"stable": true}', encoding="utf-8")

            def failing_runner(_cmd: list[str], on_line) -> int:
                on_line("Simulated training failure")
                return 1

            container.training_service = TrainingService(
                model_output_path=model_out,
                metadata_output_path=meta_out,
                runner_fn=failing_runner,
            )
            app = create_app(container=container)

            with TestClient(app) as client:
                client.post("/api/models/train/dynamic", json={"epochs": 10, "batch_size": 4})
                deadline = time.perf_counter() + 2.0
                failed_status = None
                while time.perf_counter() < deadline:
                    st = client.get("/api/models/train/status").json()
                    if st["status"] == "failed":
                        failed_status = st
                        break
                    time.sleep(0.02)

                self.assertIsNotNone(failed_status)
                self.assertFalse(failed_status["validation_passed"])
                self.assertEqual(model_out.read_bytes(), b"STABLE_WORKING_MODEL")
                self.assertEqual(meta_out.read_text(encoding="utf-8"), '{"stable": true}')

    def test_history_persistence_corruption_recovery_analytics_and_overview(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # First test corrupted history recovery directly
            hist_path = Path(tmpdir) / "runtime" / "recognition_history.json"
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            hist_path.write_text("{corrupt_json_payload", encoding="utf-8")
            recovered = HistoryService(storage_path=hist_path)
            self.assertTrue(recovered.corrupted_recovered)
            self.assertEqual(recovered.list_entries()[1], 0)

            container, _ = _setup_container(tmpdir)
            app = create_app(container=container)
            with TestClient(app) as client:
                # Commit two signs via sentence/add (NO_SIGN ignored cleanly)
                client.post("/api/recognition/sentence/add", json={"sign": "NO_SIGN"})
                client.post("/api/recognition/sentence/add", json={"sign": "A"})
                time.sleep(0.02)
                client.post("/api/recognition/sentence/add", json={"sign": "HELLO"})

                hist = client.get("/api/history").json()
                self.assertEqual(hist["total"], 2)
                signs = {e["sign"] for e in hist["entries"]}
                self.assertEqual(signs, {"A", "HELLO"})

                # Filter by sign
                filt = client.get("/api/history", params={"sign": "HEL"}).json()
                self.assertEqual(filt["filtered_count"], 1)
                self.assertEqual(filt["entries"][0]["sign"], "HELLO")

                # Analytics reflects the 2 committed history events + zero runtime latency (never faked)
                analytics = client.get("/api/analytics").json()
                self.assertEqual(analytics["total_recognition_events"], 2)
                self.assertEqual(analytics["runtime_latency"]["sample_count"], 0)
                self.assertIsNone(analytics["runtime_latency"]["avg_end_to_end_ms"])

                # Overview aggregates cleanly
                overview = client.get("/api/overview").json()
                self.assertEqual(overview["total_history_events"], 2)
                self.assertEqual(len(overview["recent_history"]), 2)
                self.assertEqual(overview["supported_static_labels"], 24)

                # Delete one entry and clear remaining
                first_id = hist["entries"][0]["id"]
                self.assertEqual(client.delete(f"/api/history/{first_id}").status_code, 200)
                self.assertEqual(client.get("/api/history").json()["total"], 1)
                self.assertEqual(client.delete("/api/history").status_code, 200)
                self.assertEqual(client.get("/api/history").json()["total"], 0)

    def test_settings_validation_persistence_and_restart_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_dir = Path(tmpdir) / "runtime"
            cfg1 = BackendSettings(runtime_dir=runtime_dir)
            c1 = build_container(settings=cfg1, load_models=False)
            app1 = create_app(container=c1)

            with TestClient(app1) as client1:
                current = client1.get("/api/settings").json()
                # Invalid hysteresis rejected with 422
                bad = dict(current)
                bad["motion_enter_threshold"] = 0.010
                bad["motion_exit_threshold"] = 0.050
                self.assertEqual(client1.put("/api/settings", json=bad).status_code, 422)

                # Valid update persisted to settings.json
                valid = dict(current)
                valid["default_mode"] = "DYNAMIC"
                valid["auto_speak"] = True
                valid["speech_rate"] = 2
                valid["static_confidence_threshold"] = 0.72
                res = client1.put("/api/settings", json=valid)
                self.assertEqual(res.status_code, 200)
                self.assertTrue((runtime_dir / "settings.json").is_file())

            # Rebuild container ("restart"): persisted settings & mode must restore automatically
            c2 = build_container(settings=BackendSettings(runtime_dir=runtime_dir), load_models=False)
            app2 = create_app(container=c2)
            with TestClient(app2) as client2:
                restored = client2.get("/api/settings").json()
                self.assertEqual(restored["default_mode"], "DYNAMIC")
                self.assertTrue(restored["auto_speak"])
                self.assertEqual(restored["speech_rate"], 2)
                self.assertAlmostEqual(restored["static_confidence_threshold"], 0.72)

                rec_status = client2.get("/api/recognition/status").json()
                self.assertEqual(rec_status["selected_mode"], "DYNAMIC")


if __name__ == "__main__":
    unittest.main()
