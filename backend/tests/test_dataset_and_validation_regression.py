"""Regression tests for Dataset Recording lifecycle & Dynamic Staged Model Validation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np

from backend.core.config import BackendSettings
from backend.core.lifecycle import BackendContainer, build_container
from backend.main import create_app
from backend.services.training_service import TrainingService, _validate_staged_dynamic_model
from src.camera import CameraError
from src.dynamic_dataset_collector import DynamicDatasetCollector, DynamicDatasetError
from src.dynamic_sign_recognizer import (
    DynamicSignRecognizer,
    DynamicSignRecognizerError,
)
from src.hand_detector import DetectedHand
from src.landmark_features import NUM_FEATURES


def _hand_landmarks(variant: int = 0) -> list[tuple[float, float, float]]:
    pts = [
        (0.25 + (i % 5) * 0.04, 0.25 + (i // 5) * 0.05, 0.0)
        for i in range(21)
    ]
    if variant:
        x8, y8, z8 = pts[8]
        pts[8] = (x8 + 0.02 * variant, y8 + 0.015 * variant, z8)
    return pts


def _make_container(
    tmpdir: str,
    *,
    min_frames: int = 12,
    max_frames: int = 45,
    max_duration: float = 5.0,
) -> tuple[BackendContainer, MagicMock, MagicMock]:
    runtime_dir = Path(tmpdir) / "runtime"
    dataset_dir = Path(tmpdir) / "dynamic_raw"
    container = build_container(
        settings=BackendSettings(runtime_dir=runtime_dir),
        load_models=False,
    )

    frame = np.full((360, 480, 3), 120, dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, frame)
    container.camera_service._init_fn = lambda camera_index=0: mock_cap

    detector = MagicMock()
    detector.detect.return_value = [
        DetectedHand(landmarks=_hand_landmarks(), handedness="Right")
    ]
    container.ai_engine._hand_detector = detector
    container.ai_engine.dynamic_collector = DynamicDatasetCollector(
        data_dir=dataset_dir,
        max_frames=max_frames,
        min_frames=min_frames,
        max_duration_seconds=max_duration,
    )
    return container, mock_cap, detector


def _write_staged_files(
    staging_dir: Path,
    *,
    class_labels: list[str] | None = None,
    test_acc: float = 0.92,
) -> tuple[Path, Path]:
    labels = class_labels or ["HELLO", "NO_SIGN", "THANK_YOU"]
    staging_dir.mkdir(parents=True, exist_ok=True)
    model_path = staging_dir / "dynamic_sign_model.keras"
    meta_path = staging_dir / "dynamic_sign_metadata.json"
    model_path.write_bytes(b"MOCK_KERAS_BYTES")
    meta_path.write_text(
        json.dumps(
            {
                "model_type": "Keras LSTM",
                "class_labels": labels,
                "input_feature_count": NUM_FEATURES,
                "sequence_length": {
                    "max_sequence_length": 20,
                    "min_sequence_length": 4,
                    "padding": "post",
                    "mask_value": 0.0,
                },
                "scaling": {
                    "type": "standard_scaler",
                    "mean": [0.0] * NUM_FEATURES,
                    "scale": [1.0] * NUM_FEATURES,
                },
                "evaluation_metrics": {
                    "test_accuracy": test_acc,
                    "macro_f1": 0.90,
                },
            }
        ),
        encoding="utf-8",
    )
    return model_path, meta_path


class TestDatasetRecordingRegression(unittest.TestCase):
    """Covers all 12 dataset recording failure/success scenarios with mocked hardware."""

    def test_camera_acquisition_succeeds_and_streams_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, _ = _make_container(tmpdir, min_frames=4)
            app = create_app(container=container)

            with TestClient(app) as client:
                res = client.post("/api/dataset/start", json={"label": "HELLO"})
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["lifecycle_state"], "RECORDING")
                self.assertTrue(body["recording"])
                self.assertTrue(body["camera_open"])
                self.assertEqual(body["camera_owner"], "dataset")

                # Warmed-up MJPEG frame must be deliverable immediately (non-black)
                chunks = bytearray()
                with client.stream("GET", "/api/dataset/stream") as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    for chunk in stream_resp.iter_bytes():
                        chunks.extend(chunk)
                        if b"\xff\xd8" in chunks:
                            break
                self.assertIn(b"\xff\xd8", chunks)

                client.post("/api/dataset/stop")
                mock_cap.release.assert_called()

    def test_camera_acquisition_fails_transitions_safely_and_releases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _, _ = _make_container(tmpdir)

            def failing_open(camera_index: int = 0):
                raise CameraError(f"Camera {camera_index} offline")

            container.camera_service._init_fn = failing_open
            app = create_app(container=container)

            with TestClient(app) as client:
                res = client.post("/api/dataset/start", json={"label": "HELLO"})
                self.assertEqual(res.status_code, 503)

                st = client.get("/api/dataset/status").json()
                self.assertEqual(st["lifecycle_state"], "ERROR")
                self.assertFalse(st["recording"])
                self.assertFalse(st["camera_open"])
                self.assertIsNone(st["camera_owner"])
                self.assertIn("Camera 0 offline", st["last_error"])

    def test_camera_already_owned_by_recognition_returns_409(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _, _ = _make_container(tmpdir)
            app = create_app(container=container)

            with TestClient(app) as client:
                self.assertEqual(client.post("/api/recognition/start").status_code, 200)
                conflict = client.post("/api/dataset/start", json={"label": "HELLO"})
                self.assertEqual(conflict.status_code, 409)
                self.assertEqual(client.get("/api/recognition/status").json()["camera_owner"], "recognition")
                client.post("/api/recognition/stop")

    def test_camera_read_failure_during_recording_releases_camera(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, _ = _make_container(tmpdir)
            reads = {"n": 0}

            def failing_read():
                reads["n"] += 1
                if reads["n"] == 1:
                    return True, np.full((360, 480, 3), 100, dtype=np.uint8)
                return False, None

            mock_cap.read.side_effect = failing_read
            app = create_app(container=container)

            with TestClient(app) as client:
                client.post("/api/dataset/start", json={"label": "HELLO"})
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/dataset/status").json()
                    if st["lifecycle_state"] == "ERROR":
                        break
                    time.sleep(0.02)

                st = client.get("/api/dataset/status").json()
                self.assertEqual(st["lifecycle_state"], "ERROR")
                self.assertFalse(st["recording"])
                self.assertIsNone(st["camera_owner"])
                mock_cap.release.assert_called()

    def test_no_hand_detected_skips_frames_and_rejects_under_minimum(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, detector = _make_container(tmpdir, min_frames=12)
            detector.detect.return_value = []
            app = create_app(container=container)

            with TestClient(app) as client:
                client.post("/api/dataset/start", json={"label": "HELLO"})
                time.sleep(0.08)
                st_mid = client.get("/api/dataset/status").json()
                self.assertEqual(st_mid["frames_captured"], 0)
                self.assertFalse(st_mid["hand_detected"])

                stop_res = client.post("/api/dataset/stop")
                self.assertEqual(stop_res.status_code, 400)
                st_after = client.get("/api/dataset/status").json()
                self.assertEqual(st_after["dynamic_total_samples"], 0)
                self.assertIsNone(st_after["camera_owner"])
                mock_cap.release.assert_called()

    def test_valid_landmarks_save_sequence_and_release_camera(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, _ = _make_container(tmpdir, min_frames=5)
            app = create_app(container=container)

            with TestClient(app) as client:
                client.post("/api/dataset/start", json={"label": "PLEASE"})
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/dataset/status").json()
                    if st["frames_captured"] >= 5 and st["hand_detected"]:
                        break
                    time.sleep(0.02)

                stop_res = client.post("/api/dataset/stop")
                self.assertEqual(stop_res.status_code, 200)
                body = stop_res.json()
                self.assertEqual(body["lifecycle_state"], "IDLE")
                self.assertEqual(body["dynamic_counts"].get("PLEASE"), 1)
                self.assertIsNotNone(body["last_saved_path"])
                self.assertTrue(Path(body["last_saved_path"]).is_file())
                self.assertIsNone(body["camera_owner"])
                mock_cap.release.assert_called()

    def test_unexpected_detector_exception_releases_camera(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, detector = _make_container(tmpdir)
            calls = {"n": 0}

            def flaky_detect(_frame, timestamp_ms=None):
                calls["n"] += 1
                if calls["n"] >= 2:
                    raise RuntimeError("Simulated detector crash")
                return [DetectedHand(landmarks=_hand_landmarks(), handedness="Right")]

            detector.detect.side_effect = flaky_detect
            app = create_app(container=container)

            with TestClient(app) as client:
                client.post("/api/dataset/start", json={"label": "HELLO"})
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/dataset/status").json()
                    if st["lifecycle_state"] == "ERROR":
                        break
                    time.sleep(0.02)

                st = client.get("/api/dataset/status").json()
                self.assertEqual(st["lifecycle_state"], "ERROR")
                self.assertIn("Simulated detector crash", st["last_error"])
                self.assertIsNone(st["camera_owner"])
                mock_cap.release.assert_called()

    def test_repeated_start_stop_cycles_no_duplicate_workers_and_shutdown_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, detector = _make_container(tmpdir, min_frames=3)
            app = create_app(container=container)

            with TestClient(app) as client:
                for idx in range(3):
                    detector.detect.return_value = [
                        DetectedHand(
                            landmarks=_hand_landmarks(variant=idx + 1),
                            handedness="Right",
                        )
                    ]
                    res = client.post("/api/dataset/start", json={"label": "HELLO"})
                    self.assertEqual(res.status_code, 200)
                    deadline = time.perf_counter() + 2.0
                    while time.perf_counter() < deadline:
                        if client.get("/api/dataset/status").json()["frames_captured"] >= 3:
                            break
                        time.sleep(0.01)
                    stop_res = client.post("/api/dataset/stop")
                    self.assertEqual(stop_res.status_code, 200)
                    self.assertEqual(stop_res.json()["dynamic_counts"]["HELLO"], idx + 1)

                active_rec_threads = [
                    t for t in threading.enumerate()
                    if t.name == "FastAPIDatasetRecorder" and t.is_alive()
                ]
                self.assertEqual(len(active_rec_threads), 0)
                self.assertEqual(mock_cap.release.call_count, 3)

                # Start another recording and test clean shutdown / backend disconnect cleanup
                client.post("/api/dataset/start", json={"label": "HELLO"})
            # Exiting TestClient triggers lifespan shutdown -> cancel_if_active()
            self.assertFalse(container.camera_service.is_running)
            self.assertIsNone(container.camera_service.owner)

    def test_persistent_camera_session_and_handmarks_rendered_across_multiple_recordings(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as tmpdir:
            container, mock_cap, detector = _make_container(tmpdir, min_frames=3)
            # Solid uniform black frame so drawn terracotta handmarks are clearly detectable
            mock_cap.read.return_value = (
                True,
                np.zeros((360, 480, 3), dtype=np.uint8),
            )
            app = create_app(container=container)

            with TestClient(app) as client:
                # 1. Start recording with keep_camera_open=True -> opens camera once
                r1 = client.post(
                    "/api/dataset/start",
                    json={"label": "HELLO", "keep_camera_open": True},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["lifecycle_state"], "RECORDING")
                self.assertTrue(r1.json()["camera_open"])

                # Verify MJPEG frame includes drawn handmarks (non-black pixels)
                jpeg_bytes = b""
                with client.stream("GET", "/api/dataset/stream") as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    buf = bytearray()
                    for chunk in stream_resp.iter_bytes():
                        buf.extend(chunk)
                        if b"\xff\xd8" in buf and b"\xff\xd9" in buf:
                            start_i = buf.index(b"\xff\xd8")
                            end_i = buf.index(b"\xff\xd9", start_i) + 2
                            jpeg_bytes = bytes(buf[start_i:end_i])
                            break
                decoded = cv2.imdecode(
                    np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                self.assertIsNotNone(decoded)
                self.assertGreater(int(decoded.max()), 50)

                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    if client.get("/api/dataset/status").json()["frames_captured"] >= 3:
                        break
                    time.sleep(0.01)

                # Stop sample 1 -> transitions to CAMERA_READY, camera stays OPEN!
                s1 = client.post("/api/dataset/stop").json()
                self.assertEqual(s1["lifecycle_state"], "CAMERA_READY")
                self.assertTrue(s1["camera_open"])
                self.assertEqual(s1["dynamic_counts"]["HELLO"], 1)
                self.assertEqual(mock_cap.release.call_count, 0)

                # Record sample 2 immediately without reopening camera (distinct hand pose)
                detector.detect.return_value = [
                    DetectedHand(landmarks=_hand_landmarks(variant=2), handedness="Right")
                ]
                r2 = client.post(
                    "/api/dataset/start",
                    json={"label": "THANK_YOU", "keep_camera_open": True},
                )
                self.assertEqual(r2.status_code, 200)
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    if client.get("/api/dataset/status").json()["frames_captured"] >= 3:
                        break
                    time.sleep(0.01)
                s2 = client.post("/api/dataset/stop").json()
                self.assertEqual(s2["lifecycle_state"], "CAMERA_READY")
                self.assertTrue(s2["camera_open"])
                self.assertEqual(s2["dynamic_counts"]["THANK_YOU"], 1)
                self.assertEqual(mock_cap.release.call_count, 0)

                # Explicit Stop Camera releases webcam cleanly
                cam_stop = client.post("/api/dataset/camera/stop").json()
                self.assertEqual(cam_stop["lifecycle_state"], "IDLE")
                self.assertFalse(cam_stop["camera_open"])
                self.assertIsNone(cam_stop["camera_owner"])
                self.assertEqual(mock_cap.release.call_count, 1)

    def test_dataset_status_polling_uses_cached_disk_stats_until_save_or_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            container, _, _ = _make_container(tmpdir, min_frames=2)
            ds = container.dataset_service
            scan_calls = {"n": 0}
            orig_scan = ds._count_dynamic_sessions

            def counted_scan():
                scan_calls["n"] += 1
                return orig_scan()

            ds._count_dynamic_sessions = counted_scan  # type: ignore[method-assign]
            app = create_app(container=container)
            with TestClient(app) as client:
                # 5 status polls should only scan disk ONCE initially
                for _ in range(5):
                    self.assertEqual(client.get("/api/dataset/status").status_code, 200)
                self.assertEqual(scan_calls["n"], 1)

                # Explicit refresh=true forces a rescan
                self.assertEqual(
                    client.get("/api/dataset/status", params={"refresh": "true"}).status_code,
                    200,
                )
                self.assertEqual(scan_calls["n"], 2)


class TestModelValidationRegression(unittest.TestCase):
    """Covers all 9 staged model validation & training safety scenarios."""

    def test_staged_validation_loads_and_runs_dummy_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            staging = Path(tmpdir) / "staging"
            model_path, meta_path = _write_staged_files(staging)

            mock_keras = MagicMock()
            mock_keras.predict.return_value = np.array([[0.82, 0.08, 0.10]])

            with patch.object(
                DynamicSignRecognizer, "_load_keras_model", return_value=mock_keras
            ):
                meta = _validate_staged_dynamic_model(model_path, meta_path)
                self.assertEqual(meta["class_labels"], ["HELLO", "NO_SIGN", "THANK_YOU"])
                called_arr = mock_keras.predict.call_args[0][0]
                self.assertEqual(called_arr.shape, (1, 20, NUM_FEATURES))
                self.assertEqual(called_arr.dtype, np.float32)

    def test_rejects_missing_model_and_missing_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            staging = Path(tmpdir) / "staging"
            model_path, meta_path = _write_staged_files(staging)

            model_path.unlink()
            with self.assertRaises(ValueError):
                _validate_staged_dynamic_model(model_path, meta_path)

            model_path.write_bytes(b"MOCK")
            meta_path.unlink()
            with self.assertRaises(ValueError):
                _validate_staged_dynamic_model(model_path, meta_path)

    def test_rejects_wrong_input_dimensions_and_invalid_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            staging = Path(tmpdir) / "staging"
            model_path, meta_path = _write_staged_files(staging)

            mock_keras = MagicMock()
            with patch.object(
                DynamicSignRecognizer, "_load_keras_model", return_value=mock_keras
            ):
                recognizer = DynamicSignRecognizer(
                    model_path=model_path, metadata_path=meta_path
                )
                with self.assertRaises(DynamicSignRecognizerError):
                    recognizer.predict_feature_sequence(np.zeros((4, 10), dtype=np.float32))
                with self.assertRaises(DynamicSignRecognizerError):
                    recognizer.predict_feature_sequence(np.zeros((2, NUM_FEATURES), dtype=np.float32))

                # NaN probability output rejected cleanly during validation
                mock_keras.predict.return_value = np.array([[np.nan, 0.5, 0.5]])
                with self.assertRaises(DynamicSignRecognizerError):
                    _validate_staged_dynamic_model(model_path, meta_path)

                # Non-probability vector sum rejected cleanly during validation
                mock_keras.predict.return_value = np.array([[2.0, 2.0, 2.0]])
                with self.assertRaises(DynamicSignRecognizerError):
                    _validate_staged_dynamic_model(model_path, meta_path)

                # Wrong class output count rejected cleanly
                mock_keras.predict.return_value = np.array([[0.5, 0.5]])
                with self.assertRaises(DynamicSignRecognizerError):
                    _validate_staged_dynamic_model(model_path, meta_path)

    def test_validation_failure_preserves_old_model_and_success_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_out = root / "models" / "dynamic_sign_model.keras"
            meta_out = root / "models" / "dynamic_sign_metadata.json"
            reports_dir = root / "reports"
            model_out.parent.mkdir(parents=True, exist_ok=True)
            model_out.write_bytes(b"ORIGINAL_MODEL")
            meta_out.write_text('{"version": "old"}', encoding="utf-8")

            def bad_runner(cmd: list[str], on_line) -> int:
                m_idx = cmd.index("--model-out") + 1
                md_idx = cmd.index("--metadata-out") + 1
                _write_staged_files(Path(cmd[m_idx]).parent)
                on_line("Training produced invalid output")
                return 0

            # Force validation failure via NaN output from staged model
            mock_bad_keras = MagicMock()
            mock_bad_keras.predict.return_value = np.array([[np.nan, 0.5, 0.5]])

            reloaded = {"called": False}
            svc_fail = TrainingService(
                model_output_path=model_out,
                metadata_output_path=meta_out,
                reports_dir=reports_dir,
                on_model_updated=lambda: reloaded.__setitem__("called", True),
                runner_fn=bad_runner,
            )

            with patch.object(
                DynamicSignRecognizer, "_load_keras_model", return_value=mock_bad_keras
            ):
                svc_fail.start_dynamic_training(epochs=5, batch_size=2)
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline:
                    st = svc_fail.get_status()
                    if st["status"] in ("succeeded", "failed"):
                        break
                    time.sleep(0.02)

            st_fail = svc_fail.get_status()
            self.assertEqual(st_fail["status"], "failed")
            self.assertEqual(st_fail["error_stage"], "validation")
            self.assertFalse(st_fail["validation_passed"])
            self.assertFalse(reloaded["called"])
            self.assertEqual(model_out.read_bytes(), b"ORIGINAL_MODEL")
            self.assertEqual(meta_out.read_text(encoding="utf-8"), '{"version": "old"}')

            # Now test successful training + real staged validation promotes atomically
            mock_good_keras = MagicMock()
            mock_good_keras.predict.return_value = np.array([[0.1, 0.1, 0.8]])

            svc_ok = TrainingService(
                model_output_path=model_out,
                metadata_output_path=meta_out,
                reports_dir=reports_dir,
                on_model_updated=lambda: reloaded.__setitem__("called", True),
                runner_fn=bad_runner,
            )

            with patch.object(
                DynamicSignRecognizer, "_load_keras_model", return_value=mock_good_keras
            ):
                svc_ok.start_dynamic_training(epochs=5, batch_size=2)
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline:
                    st = svc_ok.get_status()
                    if st["status"] in ("succeeded", "failed"):
                        break
                    time.sleep(0.02)

            st_ok = svc_ok.get_status()
            self.assertEqual(st_ok["status"], "succeeded")
            self.assertTrue(st_ok["validation_passed"])
            self.assertTrue(st_ok["model_reloaded"])
            self.assertIsNone(st_ok["error_stage"])
            self.assertTrue(reloaded["called"])
            self.assertEqual(model_out.read_bytes(), b"MOCK_KERAS_BYTES")

    def test_failed_training_process_preserves_existing_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_out = root / "models" / "dynamic_sign_model.keras"
            meta_out = root / "models" / "dynamic_sign_metadata.json"
            model_out.parent.mkdir(parents=True, exist_ok=True)
            model_out.write_bytes(b"PRODUCTION_MODEL")
            meta_out.write_text('{"stable": 1}', encoding="utf-8")

            def fail_proc(_cmd: list[str], on_line) -> int:
                on_line("Training aborted cleanly")
                return 2

            svc = TrainingService(
                model_output_path=model_out,
                metadata_output_path=meta_out,
                runner_fn=fail_proc,
            )
            svc.start_dynamic_training(epochs=5, batch_size=2)
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                if svc.get_status()["status"] == "failed":
                    break
                time.sleep(0.02)

            st = svc.get_status()
            self.assertEqual(st["status"], "failed")
            self.assertEqual(st["error_stage"], "training")
            self.assertEqual(model_out.read_bytes(), b"PRODUCTION_MODEL")
            self.assertEqual(meta_out.read_text(encoding="utf-8"), '{"stable": 1}')


if __name__ == "__main__":
    unittest.main()
