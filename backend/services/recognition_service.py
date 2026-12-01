"""Recognition lifecycle service managing camera capture, streaming, and inference."""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import threading
import time
from typing import Any, Deque, Optional, Sequence

import cv2
import numpy as np

from backend.schemas.recognition import RecognitionModeSchema, RecognitionStatusResponse
from backend.services.ai_engine import AIEngine, EngineFrameOutput
from backend.services.camera_service import CameraService
from backend.services.hand_overlay import draw_hand_skeleton_bgr
from backend.services.history_service import HistoryService
from src.camera import CameraError

logger = logging.getLogger("signsense.backend.recognition")

PREVIEW_WIDTH = 480
PREVIEW_HEIGHT = 360
PREVIEW_JPEG_QUALITY = 70
WS_EMIT_INTERVAL_SECONDS = 0.08  # ~12.5 Hz steady state; transitions push immediately


class RecognitionService:
    """Controls background live recognition without blocking FastAPI's event loop."""

    def __init__(
        self,
        ai_engine: AIEngine,
        camera_service: CameraService,
        history_service: Optional[HistoryService] = None,
    ) -> None:
        self.ai_engine = ai_engine
        self.camera_service = camera_service
        self.history_service = history_service
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self._fps: float = 0.0
        self._latest_output: Optional[EngineFrameOutput] = None
        self._last_error: Optional[str] = None

        # Runtime performance metrics collected cleanly from actual frames
        self._e2e_latencies: Deque[float] = deque(maxlen=250)
        self._static_latencies: Deque[float] = deque(maxlen=250)
        self._dynamic_latencies: Deque[float] = deque(maxlen=250)
        self._fps_samples: Deque[float] = deque(maxlen=250)

        # Reduced-resolution MJPEG preview state
        self._frame_condition = threading.Condition()
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

        # Asyncio WebSocket broadcaster attached during FastAPI lifespan
        self._ws_loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_manager: Optional[Any] = None

    def set_broadcaster(
        self,
        loop: Optional[asyncio.AbstractEventLoop],
        ws_manager: Optional[Any],
    ) -> None:
        """Attach or detach the asyncio event loop & WebSocket manager."""
        with self._lock:
            self._ws_loop = loop
            self._ws_manager = ws_manager

    @property
    def is_recognition_active(self) -> bool:
        """Return True while recognition owns the camera and worker isn't stopping."""
        return (
            self.camera_service.is_running
            and self.camera_service.owner == "recognition"
            and not self._stop_event.is_set()
        )

    def start(self, spawn_worker: bool = True) -> RecognitionStatusResponse:
        """Open camera for recognition and start background inference worker."""
        with self._lock:
            self.ai_engine.ensure_hand_detector()
            self.camera_service.start(owner="recognition")
            self.ai_engine.reset_transient_state()
            self._fps = 0.0
            self._latest_output = None
            self._last_error = None
            with self._frame_condition:
                self._latest_jpeg = None
                self._frame_seq += 1
                self._frame_condition.notify_all()

            if spawn_worker:
                self._stop_event.clear()
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="FastAPIRecognitionWorker",
                    daemon=True,
                )
                self._worker.start()

            return self.get_status()

    def stop(self) -> RecognitionStatusResponse:
        """Stop the background worker and release the webcam."""
        self._stop_event.set()
        with self._frame_condition:
            self._frame_condition.notify_all()

        worker: Optional[threading.Thread]
        with self._lock:
            worker = self._worker
            self._worker = None

        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)

        self.camera_service.stop(owner="recognition")
        with self._lock:
            self._fps = 0.0
            self._latest_output = None
            self.ai_engine.reset_transient_state()
            with self._frame_condition:
                self._latest_jpeg = None
                self._frame_seq += 1
                self._frame_condition.notify_all()
            return self.get_status()

    def set_mode(self, mode: RecognitionModeSchema) -> RecognitionStatusResponse:
        """Update the recognition mode (AUTO, STATIC, or DYNAMIC)."""
        with self._lock:
            self.ai_engine.set_mode(mode.value)
            status = self.get_status()
        self._emit_ws_event("recognition_update", status.model_dump(mode="json"))
        return status

    def add_sentence_sign(self, sign: Optional[str] = None) -> RecognitionStatusResponse:
        """Append the provided sign or latest detected sign to the sentence builder."""
        recorded_payload: Optional[dict[str, Any]] = None
        with self._lock:
            target = sign
            confidence: Optional[float] = None
            if target is None and self._latest_output is not None:
                candidate = (
                    self._latest_output.stable_label
                    or self._latest_output.current_label
                )
                if candidate and candidate != "NO_SIGN":
                    target = candidate
                confidence = self._latest_output.confidence
            elif self._latest_output is not None:
                confidence = self._latest_output.confidence

            before = self.ai_engine.sentence_builder.text
            after = self.ai_engine.sentence_add(target)
            status = self.get_status()
            if after != before and target:
                recorded_payload = {
                    "sign": target,
                    "mode": status.selected_mode.value,
                    "pipeline": status.active_pipeline,
                    "confidence": confidence,
                    "spoken": self.ai_engine.settings.auto_speak,
                }
        if recorded_payload is not None and self.history_service is not None:
            self.history_service.record_event(**recorded_payload)
        self._emit_ws_event("recognition_update", status.model_dump(mode="json"))
        return status

    def backspace_sentence(self) -> RecognitionStatusResponse:
        """Remove the last character or word from the sentence builder."""
        with self._lock:
            self.ai_engine.sentence_backspace()
            status = self.get_status()
        self._emit_ws_event("recognition_update", status.model_dump(mode="json"))
        return status

    def undo_sentence(self) -> RecognitionStatusResponse:
        """Revert the previous sentence modification."""
        with self._lock:
            self.ai_engine.sentence_undo()
            status = self.get_status()
        self._emit_ws_event("recognition_update", status.model_dump(mode="json"))
        return status

    def insert_sentence_space(self) -> RecognitionStatusResponse:
        """Insert a space in the active sentence."""
        with self._lock:
            self.ai_engine.sentence_space()
            status = self.get_status()
        self._emit_ws_event("recognition_update", status.model_dump(mode="json"))
        return status

    def clear_sentence(self) -> RecognitionStatusResponse:
        """Clear the active sentence."""
        with self._lock:
            self.ai_engine.sentence_clear()
            status = self.get_status()
        self._emit_ws_event("recognition_update", status.model_dump(mode="json"))
        return status

    def speak_sentence(
        self, text: Optional[str] = None, interrupt: bool = True
    ) -> dict[str, Any]:
        """Speak the supplied text or current sentence via offline TTS."""
        with self._lock:
            phrase = (
                text if text is not None else self.ai_engine.sentence_builder.text
            ).strip()
        if not phrase:
            return {"spoken": False, "text": "", "reason": "No text available to speak"}
        spoken = self.ai_engine.speech_service.speak(phrase, interrupt=interrupt)
        return {"spoken": spoken, "text": phrase}

    def stop_speech(self) -> dict[str, Any]:
        """Cancel any active offline speech synthesis."""
        self.ai_engine.speech_service.stop()
        return {"stopped": True}

    def get_speech_status(self) -> dict[str, Any]:
        """Return offline speech synthesizer availability, status, and rate."""
        return self.ai_engine.speech_service.get_status()

    def get_latency_stats(self) -> dict[str, Any]:
        """Return measured runtime inference latency statistics from live sessions."""
        with self._lock:
            e2e = list(self._e2e_latencies)
            static = list(self._static_latencies)
            dynamic = list(self._dynamic_latencies)
            fps_vals = list(self._fps_samples)

        if not e2e:
            return {
                "sample_count": 0,
                "avg_end_to_end_ms": None,
                "static_sample_count": 0,
                "avg_static_ms": None,
                "dynamic_sample_count": 0,
                "avg_dynamic_ms": None,
                "avg_fps": None,
                "note": "No live recognition frames processed in this backend session yet.",
            }

        return {
            "sample_count": len(e2e),
            "avg_end_to_end_ms": round(sum(e2e) / len(e2e), 2),
            "static_sample_count": len(static),
            "avg_static_ms": round(sum(static) / len(static), 2) if static else None,
            "dynamic_sample_count": len(dynamic),
            "avg_dynamic_ms": round(sum(dynamic) / len(dynamic), 2) if dynamic else None,
            "avg_fps": round(sum(fps_vals) / len(fps_vals), 2) if fps_vals else None,
            "note": f"Measured live across {len(e2e)} recent recognition frames.",
        }

    def wait_for_preview_frame(
        self, last_seq: int, timeout: float = 0.5
    ) -> tuple[int, Optional[bytes]]:
        """Block a stream thread until a newer JPEG frame is available or stream stops."""
        with self._frame_condition:
            if self._frame_seq == last_seq and self.is_recognition_active:
                self._frame_condition.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def get_status(self) -> RecognitionStatusResponse:
        """Return a snapshot of the real engine status without fake predictions."""
        with self._lock:
            running = (
                self.camera_service.is_running
                and self.camera_service.owner == "recognition"
            )
            latest = self._latest_output if running else None
            selected = self.ai_engine.mode_manager.selected_mode.value
            active = self.ai_engine.mode_manager.active_mode.value
            last_err = self._last_error or self.camera_service.last_error

            if latest is not None:
                status_message = latest.status_message
            elif last_err:
                status_message = f"Camera error: {last_err}"
            elif running:
                status_message = "Waiting for camera frame..."
            else:
                status_message = "Camera stopped"

            return RecognitionStatusResponse(
                camera_running=self.camera_service.is_running,
                camera_owner=self.camera_service.owner,
                selected_mode=RecognitionModeSchema(selected),
                active_pipeline=active,  # type: ignore[arg-type]
                hand_detected=latest.hand_detected if latest else False,
                handedness=latest.handedness if latest else None,
                landmarks=latest.landmarks if latest else [],
                fps=round(self._fps, 2) if running else 0.0,
                inference_ms=round(latest.inference_ms, 2) if latest else 0.0,
                current_label=latest.current_label if latest else None,
                stable_label=latest.stable_label if latest else None,
                committed_sign=latest.committed_sign if latest else None,
                confidence=latest.confidence if latest else None,
                score_type=latest.score_type if latest else "none",
                status_message=status_message,
                sentence_text=self.ai_engine.sentence_builder.text,
                is_recording_dataset=self.ai_engine.dynamic_collector.is_recording,
                last_error=last_err,
            )

    def _encode_preview_jpeg(
        self,
        frame_bgr: np.ndarray,
        landmarks: Sequence[Sequence[float]] = (),
    ) -> Optional[bytes]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        height, width = frame_bgr.shape[:2]
        if width != PREVIEW_WIDTH or height != PREVIEW_HEIGHT:
            resized = cv2.resize(
                frame_bgr,
                (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = frame_bgr
        if landmarks:
            # Draw directly on the resized MJPEG frame so landmarks stay pixel-locked with 0 lag.
            resized = draw_hand_skeleton_bgr(resized, [landmarks])
        ok, buf = cv2.imencode(
            ".jpg",
            resized,
            [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY],
        )
        if not ok:
            return None
        return buf.tobytes()

    def _emit_ws_event(self, event_type: str, payload: dict[str, Any]) -> None:
        loop = self._ws_loop
        manager = self._ws_manager
        if loop is None or manager is None or loop.is_closed():
            return
        if getattr(manager, "active_count", 0) <= 0:
            return
        try:
            asyncio.run_coroutine_threadsafe(
                manager.broadcast(event_type, payload),
                loop,
            )
        except Exception:
            # Event loop may be shutting down; ignore cleanly.
            pass

    def _worker_loop(self) -> None:
        prev_time = time.perf_counter()
        last_ws_emit = 0.0
        prev_sig: Optional[tuple[Any, ...]] = None

        try:
            while not self._stop_event.is_set() and self.camera_service.is_running:
                try:
                    ok, frame = self.camera_service.read()
                    if not ok or frame is None:
                        raise CameraError("Camera returned an empty frame.")

                    now = time.perf_counter()
                    elapsed = now - prev_time
                    fps = (1.0 / elapsed) if elapsed > 0 else 0.0
                    prev_time = now

                    frame_t0 = time.perf_counter()
                    output = self.ai_engine.process_frame(frame, now=now)
                    e2e_ms = (time.perf_counter() - frame_t0) * 1000.0
                    preview_src = (
                        output.processed_frame_bgr
                        if output.processed_frame_bgr is not None
                        else frame
                    )
                    jpeg_bytes = self._encode_preview_jpeg(
                        preview_src,
                        landmarks=output.landmarks,
                    )

                    with self._lock:
                        self._fps = fps
                        self._latest_output = output
                        self._last_error = None
                        self._e2e_latencies.append(e2e_ms)
                        if fps > 0:
                            self._fps_samples.append(fps)
                        if output.inference_ms > 0:
                            if output.active_pipeline.value == "STATIC":
                                self._static_latencies.append(output.inference_ms)
                            else:
                                self._dynamic_latencies.append(output.inference_ms)
                        status_snapshot = self.get_status()

                    if (
                        output.committed_sign is not None
                        and self.history_service is not None
                    ):
                        self.history_service.record_event(
                            sign=output.committed_sign,
                            mode=output.selected_mode.value,
                            pipeline=output.active_pipeline.value,
                            confidence=output.confidence,
                            spoken=self.ai_engine.settings.auto_speak,
                        )

                    if jpeg_bytes is not None:
                        with self._frame_condition:
                            self._latest_jpeg = jpeg_bytes
                            self._frame_seq += 1
                            self._frame_condition.notify_all()

                    sig = (
                        output.hand_detected,
                        output.active_pipeline.value,
                        output.current_label,
                        output.stable_label,
                        output.committed_sign,
                        output.sentence_text,
                    )
                    should_emit = (
                        sig != prev_sig
                        or output.committed_sign is not None
                        or (now - last_ws_emit) >= WS_EMIT_INTERVAL_SECONDS
                    )
                    if should_emit:
                        prev_sig = sig
                        last_ws_emit = now
                        self._emit_ws_event(
                            "recognition_update",
                            status_snapshot.model_dump(mode="json"),
                        )

                except CameraError as exc:
                    logger.warning("Camera disconnected during recognition: %s", exc)
                    with self._lock:
                        self._last_error = str(exc)
                        self._fps = 0.0
                        self._latest_output = None
                    self.camera_service.stop(owner="recognition")
                    self._emit_ws_event("error", {"message": str(exc)})
                    self._emit_ws_event(
                        "camera_status",
                        {"running": False, "owner": None, "error": str(exc)},
                    )
                    self._emit_ws_event(
                        "recognition_update",
                        self.get_status().model_dump(mode="json"),
                    )
                    break
                except Exception as exc:
                    logger.exception("Unexpected recognition worker failure: %s", exc)
                    with self._lock:
                        self._last_error = str(exc)
                    self._emit_ws_event("error", {"message": str(exc)})
                    self._emit_ws_event(
                        "recognition_update",
                        self.get_status().model_dump(mode="json"),
                    )
                    break
                time.sleep(0.005)
        finally:
            with self._frame_condition:
                self._latest_jpeg = None
                self._frame_seq += 1
                self._frame_condition.notify_all()
