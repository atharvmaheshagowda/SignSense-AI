"""Phase 8.3 automated tests for real-time recognition worker, WebSocket, and MJPEG stream."""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import cv2
import numpy as np

from backend.core.config import BackendSettings
from backend.core.lifecycle import BackendContainer, build_container
from backend.main import create_app
from backend.schemas.recognition import RecognitionModeSchema
from src.hand_detector import DetectedHand
from src.sign_recognizer import PredictionResult


def _make_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [
        (0.25 + (i % 5) * 0.04 + offset, 0.30 + (i // 5) * 0.05, 0.0)
        for i in range(21)
    ]


class _FakeStaticRecognizer:
    def __init__(self, label: str = "A", score: float = 0.94) -> None:
        self.label = label
        self.score = score
        self.confidence_threshold = 0.65

    def predict_landmarks(self, _landmarks) -> PredictionResult:
        return PredictionResult(
            label=self.label,
            raw_label=self.label,
            score=self.score,
            score_type="probability",
            is_confident=True,
        )


class _FakeDynamicRecognizer:
    def __init__(self, label: str = "HELLO", score: float = 0.92) -> None:
        self.label = label
        self.score = score
        self.confidence_threshold = 0.70
        self.is_trained = True
        self.sequence_buffer = MagicMock()
        self.sequence_buffer.is_ready = True

    def push_landmarks(self, _landmarks) -> None:
        return None

    def predict_sequence(self) -> PredictionResult:
        return PredictionResult(
            label=self.label,
            raw_label=self.label,
            score=self.score,
            score_type="probability",
            is_confident=True,
        )

    def reset(self) -> None:
        return None


def _build_mocked_container(
    *,
    hands_enabled: bool = True,
    dynamic_label: str = "HELLO",
    static_label: str = "A",
) -> tuple[BackendContainer, MagicMock, _FakeStaticRecognizer, _FakeDynamicRecognizer]:
    container = build_container(settings=BackendSettings(), load_models=False)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    frame[:, :, 1] = 80

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, frame)
    container.camera_service._init_fn = lambda camera_index=0: mock_cap

    detector = MagicMock()
    if hands_enabled:
        detector.detect.return_value = [
            DetectedHand(landmarks=_make_landmarks(), handedness="Right")
        ]
    else:
        detector.detect.return_value = []
    container.ai_engine._hand_detector = detector

    static_rec = _FakeStaticRecognizer(label=static_label)
    dynamic_rec = _FakeDynamicRecognizer(label=dynamic_label)
    container.ai_engine.static_recognizer = static_rec  # type: ignore[assignment]
    container.ai_engine.dynamic_recognizer = dynamic_rec  # type: ignore[assignment]
    container.ai_engine.speech_service.speak = MagicMock(return_value=True)  # type: ignore[method-assign]
    container.ai_engine.speech_service.stop = MagicMock()  # type: ignore[method-assign]

    return container, mock_cap, static_rec, dynamic_rec


class TestRealtimePipelinePhase83(unittest.TestCase):
    """Covers real-time worker, WebSocket updates, MJPEG streaming, and recovery."""

    def test_worker_lifecycle_websocket_updates_and_mode_switching(self) -> None:
        container, mock_cap, _, _ = _build_mocked_container(dynamic_label="HELLO")
        app = create_app(container=container)

        with TestClient(app) as client:
            with client.websocket_connect("/ws/recognition") as ws:
                # Drain initial 4 events (connection_status, camera_status, recognition_mode, recognition_update)
                initial_types = [ws.receive_json()["type"] for _ in range(4)]
                self.assertEqual(
                    initial_types,
                    [
                        "connection_status",
                        "camera_status",
                        "recognition_mode",
                        "recognition_update",
                    ],
                )

                # Switch mode to STATIC and verify broadcast + status
                mode_resp = client.post("/api/recognition/mode", json={"mode": "STATIC"})
                self.assertEqual(mode_resp.status_code, 200)
                self.assertEqual(mode_resp.json()["selected_mode"], "STATIC")
                self.assertEqual(mode_resp.json()["active_pipeline"], "STATIC")

                start_resp = client.post("/api/recognition/start")
                self.assertEqual(start_resp.status_code, 200)
                self.assertTrue(start_resp.json()["camera_running"])

                # Receive live WebSocket recognition_update from background worker
                saw_live_prediction = False
                for _ in range(25):
                    event = ws.receive_json()
                    if event["type"] == "error":
                        self.fail(f"Unexpected worker error event: {event}")
                    if event["type"] == "recognition_update":
                        payload = event["payload"]
                        if (
                            payload["camera_running"]
                            and payload["hand_detected"]
                            and payload["current_label"] == "A"
                        ):
                            self.assertEqual(len(payload["landmarks"]), 21)
                            self.assertGreaterEqual(payload["confidence"], 0.9)
                            saw_live_prediction = True
                            break

                self.assertTrue(saw_live_prediction)

                # Wait briefly so JPEG frame is ready and verify MJPEG stream
                time.sleep(0.05)
                stream_chunks = bytearray()
                with client.stream("GET", "/api/recognition/stream") as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertIn(
                        "multipart/x-mixed-replace",
                        stream_resp.headers["content-type"],
                    )
                    for chunk in stream_resp.iter_bytes():
                        stream_chunks.extend(chunk)
                        if b"--frame" in stream_chunks and b"\xff\xd8" in stream_chunks:
                            break

                self.assertIn(b"--frame", stream_chunks)
                self.assertIn(b"\xff\xd8", stream_chunks)  # JPEG SOI marker

                # Stop and verify camera released + restart works cleanly
                stop_resp = client.post("/api/recognition/stop")
                self.assertEqual(stop_resp.status_code, 200)
                self.assertFalse(stop_resp.json()["camera_running"])
                self.assertIsNone(stop_resp.json()["camera_owner"])
                mock_cap.release.assert_called()

                # Restart works after stop
                restart_resp = client.post("/api/recognition/start")
                self.assertEqual(restart_resp.status_code, 200)
                self.assertTrue(restart_resp.json()["camera_running"])
                client.post("/api/recognition/stop")

    def test_mjpeg_stream_returns_409_when_camera_inactive(self) -> None:
        container, _, _, _ = _build_mocked_container()
        app = create_app(container=container)

        with TestClient(app) as client:
            resp = client.get("/api/recognition/stream")
            self.assertEqual(resp.status_code, 409)

    def test_no_hand_and_no_sign_suppression_and_sentence_speech_routes(self) -> None:
        container, _, _, dynamic_rec = _build_mocked_container(
            hands_enabled=False, dynamic_label="NO_SIGN"
        )
        app = create_app(container=container)

        with TestClient(app) as client:
            # Test NO_SIGN does not commit to sentence in DYNAMIC mode
            container.recognition_service.set_mode(RecognitionModeSchema.DYNAMIC)
            frame = np.zeros((360, 480, 3), dtype=np.uint8)
            no_hand_out = container.ai_engine.process_frame(frame, now=1.0)
            self.assertFalse(no_hand_out.hand_detected)
            self.assertEqual(no_hand_out.status_message, "No hand detected")
            self.assertEqual(no_hand_out.sentence_text, "")

            # Enable hand with NO_SIGN label -> must never append
            container.ai_engine._hand_detector.detect.return_value = [  # type: ignore[union-attr]
                DetectedHand(landmarks=_make_landmarks(), handedness="Right")
            ]
            for i in range(6):
                no_sign_out = container.ai_engine.process_frame(
                    frame, now=2.0 + i * 0.25
                )
            self.assertEqual(no_sign_out.current_label, "NO_SIGN")
            self.assertEqual(no_sign_out.sentence_text, "")

            # Switch to HELLO and trigger once -> commits ONCE even across repeated calls (duplicate guard)
            dynamic_rec.label = "HELLO"
            committed = []
            for i in range(10):
                out = container.ai_engine.process_frame(frame, now=5.0 + i * 0.25)
                if out.committed_sign:
                    committed.append(out.committed_sign)
            self.assertEqual(committed, ["HELLO"])
            self.assertEqual(container.ai_engine.sentence_builder.text, "HELLO")

            # Sentence REST controls + speech controls
            res = client.post("/api/recognition/sentence/space")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["sentence_text"], "HELLO ")

            res = client.post("/api/recognition/sentence/add", json={"sign": "A"})
            self.assertEqual(res.json()["sentence_text"], "HELLO A")

            speak_res = client.post("/api/recognition/speech/speak", json={})
            self.assertEqual(speak_res.status_code, 200)
            self.assertTrue(speak_res.json()["spoken"])
            self.assertEqual(speak_res.json()["text"], "HELLO A")
            container.ai_engine.speech_service.speak.assert_called()

            stop_speech_res = client.post("/api/recognition/speech/stop")
            self.assertEqual(stop_speech_res.status_code, 200)
            self.assertTrue(stop_speech_res.json()["stopped"])
            container.ai_engine.speech_service.stop.assert_called()

            undo_res = client.post("/api/recognition/sentence/undo")
            self.assertEqual(undo_res.json()["sentence_text"], "HELLO ")

            back_res = client.post("/api/recognition/sentence/backspace")
            self.assertEqual(back_res.json()["sentence_text"], "HELLO")

            clear_res = client.post("/api/recognition/sentence/clear")
            self.assertEqual(clear_res.json()["sentence_text"], "")

    def test_camera_disconnect_emits_error_and_releases_ownership(self) -> None:
        container, mock_cap, _, _ = _build_mocked_container()
        app = create_app(container=container)

        # Fail read after first call inside worker loop
        call_count = {"n": 0}
        lock = threading.Lock()

        def _failing_read() -> tuple[bool, np.ndarray]:
            with lock:
                call_count["n"] += 1
                if call_count["n"] >= 2:
                    return False, None  # type: ignore[return-value]
                return True, np.zeros((360, 480, 3), dtype=np.uint8)

        mock_cap.read.side_effect = _failing_read

        with TestClient(app) as client:
            with client.websocket_connect("/ws/recognition") as ws:
                for _ in range(4):
                    ws.receive_json()

                client.post("/api/recognition/start")

                saw_error = False
                for _ in range(20):
                    ev = ws.receive_json()
                    if ev["type"] == "error":
                        saw_error = True
                        break

                self.assertTrue(saw_error)
                status = client.get("/api/recognition/status").json()
                self.assertFalse(status["camera_running"])
                self.assertIsNotNone(status["last_error"])

    def test_preview_jpeg_draws_landmarks_at_scaled_coordinates(self) -> None:
        container, _, _, _ = _build_mocked_container()
        frame_16_9 = np.zeros((720, 1280, 3), dtype=np.uint8)
        landmarks = [[0.5, 0.5] for _ in range(21)]
        landmarks[4] = [0.25, 0.50]   # Cream fingertip at (120, 180) on 480x360
        landmarks[8] = [0.75, 0.50]   # Cream fingertip at (360, 180) on 480x360

        jpeg_bytes = container.recognition_service._encode_preview_jpeg(
            frame_16_9,
            landmarks=landmarks,
        )
        self.assertIsNotNone(jpeg_bytes)

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[:2], (360, 480))
        self.assertGreater(int(decoded[180, 120].min()), 200)
        self.assertGreater(int(decoded[180, 360].min()), 200)
        self.assertLess(int(decoded[10, 10].max()), 15)


if __name__ == "__main__":
    unittest.main()
