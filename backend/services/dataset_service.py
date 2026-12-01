"""Dataset inspection, persistent camera preview with handmarks, and dynamic sequence recording."""

from __future__ import annotations

import csv
import json
import logging
import threading
import time
from typing import Any, Dict, Literal, Optional, Sequence

import cv2
import numpy as np

from backend.schemas.recognition import DatasetLabelsResponse, DatasetStatusResponse
from backend.services.ai_engine import AIEngine
from backend.services.camera_service import CameraConflictError, CameraService
from backend.services.hand_overlay import draw_hand_skeleton_bgr
from src.camera import CameraError
from src.dataset_collector import DEFAULT_DATASET_PATH
from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_LABELS, DynamicDatasetError
from src.hand_detector import HandDetectorError
from src.landmark_features import ASL_STATIC_CLASSES

logger = logging.getLogger("signsense.backend.dataset")

PREVIEW_WIDTH = 480
PREVIEW_HEIGHT = 360
PREVIEW_JPEG_QUALITY = 70
DIAGNOSTIC_LOG_INTERVAL_S = 0.75

LifecycleState = Literal[
    "IDLE", "ACQUIRING_CAMERA", "CAMERA_READY", "RECORDING", "SAVING", "ERROR"
]


class DatasetService:
    """Manages dataset camera ownership, live handmark preview, and dynamic recording."""

    def __init__(
        self,
        ai_engine: AIEngine,
        camera_service: CameraService,
    ) -> None:
        self.ai_engine = ai_engine
        self.camera_service = camera_service
        self._state_lock = threading.RLock()
        self._collector_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self._lifecycle_state: LifecycleState = "IDLE"
        self._keep_camera_open: bool = False
        self._active_label: str = ""
        self._last_saved_path: Optional[str] = None
        self._last_error: Optional[str] = None
        self._status_message: str = "Ready"
        self._hand_detected: bool = False

        # Cached disk statistics (invalidated on save / explicit refresh)
        self._stats_cache_lock = threading.RLock()
        self._cached_data_dir: Optional[str] = None
        self._cached_session_counts: Dict[str, int] = {}
        self._cached_static_samples: int = 0
        self._stats_cache_dirty: bool = True

        # Preview stream state when owner == 'dataset'
        self._frame_condition = threading.Condition()
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

    @property
    def lifecycle_state(self) -> LifecycleState:
        with self._state_lock:
            return self._lifecycle_state

    @property
    def is_dataset_active(self) -> bool:
        """Return True while dataset camera preview or recording is active."""
        with self._state_lock:
            state_active = self._lifecycle_state in (
                "CAMERA_READY",
                "RECORDING",
                "SAVING",
            )
        return (
            state_active
            and self.camera_service.is_running
            and self.camera_service.owner == "dataset"
            and not self._stop_event.is_set()
        )

    def _count_static_samples(self) -> int:
        if not DEFAULT_DATASET_PATH.is_file():
            return 0
        try:
            with DEFAULT_DATASET_PATH.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                next(reader, None)
                return sum(1 for row in reader if row)
        except OSError:
            return 0

    def _count_dynamic_sessions(self) -> Dict[str, int]:
        """Count distinct collection session_ids per recorded dynamic label."""
        data_dir = self.ai_engine.dynamic_collector.data_dir
        if not data_dir.is_dir():
            return {}
        sessions_by_label: Dict[str, set[str]] = {}
        for label_dir in sorted(data_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name.upper()
            seen: set[str] = set()
            for sample_file in label_dir.glob("*.json"):
                try:
                    data = json.loads(sample_file.read_text(encoding="utf-8"))
                    sid = str(data.get("session_id") or "").strip()
                    if sid:
                        seen.add(sid)
                except (OSError, json.JSONDecodeError):
                    continue
            sessions_by_label[label] = seen
        return {lbl: len(sids) for lbl, sids in sessions_by_label.items()}

    def _invalidate_stats_cache(self) -> None:
        with self._stats_cache_lock:
            self._stats_cache_dirty = True

    def _get_cached_disk_stats(self, refresh: bool = False) -> tuple[Dict[str, int], int]:
        """Return cached (dynamic_session_counts, static_total_samples) unless dirty or refreshed."""
        data_dir_str = str(self.ai_engine.dynamic_collector.data_dir)
        with self._stats_cache_lock:
            needs_scan = (
                refresh
                or self._stats_cache_dirty
                or self._cached_data_dir != data_dir_str
            )
            if not needs_scan:
                return dict(self._cached_session_counts), self._cached_static_samples

        session_counts = self._count_dynamic_sessions()
        static_samples = self._count_static_samples()
        with self._stats_cache_lock:
            self._cached_data_dir = data_dir_str
            self._cached_session_counts = dict(session_counts)
            self._cached_static_samples = static_samples
            self._stats_cache_dirty = False
            return dict(session_counts), static_samples

    def get_labels(self) -> DatasetLabelsResponse:
        stats = self.ai_engine.dynamic_collector.get_statistics()
        return DatasetLabelsResponse(
            static_classes=list(ASL_STATIC_CLASSES),
            dynamic_preset_labels=list(DEFAULT_DYNAMIC_LABELS),
            recorded_dynamic_labels=sorted(stats["counts"].keys()),
        )

    def get_status(self, refresh: bool = False) -> DatasetStatusResponse:
        collector = self.ai_engine.dynamic_collector
        stats = collector.get_statistics()
        session_counts, static_samples = self._get_cached_disk_stats(refresh=refresh)
        cam_owner = self.camera_service.owner
        cam_open = self.camera_service.is_running

        with self._state_lock:
            state = self._lifecycle_state
            is_recording = state == "RECORDING" and collector.is_recording
            hand_ok = (
                self._hand_detected
                if state in ("CAMERA_READY", "RECORDING") and cam_open
                else False
            )
            return DatasetStatusResponse(
                lifecycle_state=state,
                recording=is_recording,
                active_label=collector.active_label or self._active_label,
                frames_captured=collector.frame_count,
                elapsed_seconds=round(collector.get_elapsed_seconds(), 2),
                max_duration_seconds=collector.max_duration_seconds,
                dynamic_total_samples=int(stats["total_samples"]),
                dynamic_counts=dict(stats["counts"]),
                dynamic_session_counts=session_counts,
                static_csv_exists=DEFAULT_DATASET_PATH.is_file(),
                static_total_samples=static_samples,
                last_saved_path=self._last_saved_path,
                last_error=self._last_error,
                status_message=self._status_message,
                camera_owner=cam_owner,
                camera_open=cam_open,
                hand_detected=hand_ok,
            )

    def wait_for_preview_frame(
        self, last_seq: int, timeout: float = 0.4
    ) -> tuple[int, Optional[bytes]]:
        """Block until a newer dataset preview JPEG frame arrives or stream stops."""
        with self._frame_condition:
            if self._frame_seq == last_seq and self.is_dataset_active:
                self._frame_condition.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def _encode_preview_jpeg(
        self, frame_bgr: np.ndarray, hands: Sequence[Any] = ()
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
        annotated = draw_hand_skeleton_bgr(resized, hands)
        ok, buf = cv2.imencode(
            ".jpg",
            annotated,
            [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY],
        )
        return buf.tobytes() if ok else None

    def _notify_preview_reset(self, jpeg_bytes: Optional[bytes] = None) -> None:
        with self._frame_condition:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_condition.notify_all()

    def _ensure_camera_acquired(self, spawn_worker: bool = True) -> None:
        """Acquire webcam for dataset preview/recording cleanly and warm up first frame."""
        already_open = (
            self.camera_service.is_running
            and self.camera_service.owner == "dataset"
        )
        if already_open:
            # Ensure preview worker is alive if requested
            with self._state_lock:
                worker_alive = self._worker is not None and self._worker.is_alive()
            if spawn_worker and not worker_alive:
                self._start_worker_locked()
            return

        if self.camera_service.is_running:
            owner = self.camera_service.owner or "another service"
            raise CameraConflictError(
                f"Camera is currently owned by '{owner}'. Stop '{owner}' before using Dataset Collection."
            )

        with self._state_lock:
            if self._worker is not None and self._worker.is_alive():
                raise DynamicDatasetError("Previous dataset worker is still shutting down.")
            self._lifecycle_state = "ACQUIRING_CAMERA"
            self._last_error = None
            self._hand_detected = False
            self._status_message = "Initializing detector and acquiring webcam..."
            self._stop_event.clear()

        self._notify_preview_reset(None)
        acquired_camera = False
        try:
            detector = self.ai_engine.ensure_hand_detector()
            self.camera_service.start(owner="dataset")
            acquired_camera = True

            if spawn_worker:
                ok, warmup_frame = self.camera_service.read()
                if not ok or warmup_frame is None:
                    raise CameraError("Camera opened but failed to deliver an initial frame.")
                if self.ai_engine.settings.mirror_camera:
                    warmup_frame = cv2.flip(warmup_frame, 1)
                hands = detector.detect(
                    warmup_frame, timestamp_ms=int(time.perf_counter() * 1000)
                )
                with self._state_lock:
                    self._hand_detected = bool(hands)
                warmup_jpeg = self._encode_preview_jpeg(warmup_frame, hands)
                if warmup_jpeg is not None:
                    self._notify_preview_reset(warmup_jpeg)
                self._start_worker_locked()
        except Exception:
            if acquired_camera or self.camera_service.owner == "dataset":
                try:
                    self.camera_service.stop(owner="dataset")
                except CameraConflictError:
                    pass
            raise

    def _start_worker_locked(self) -> None:
        self._stop_event.clear()
        worker = threading.Thread(
            target=self._record_loop,
            name="FastAPIDatasetRecorder",
            daemon=True,
        )
        with self._state_lock:
            self._worker = worker
        worker.start()

    def start_camera(self) -> DatasetStatusResponse:
        """Open the webcam exclusively for persistent Dataset preview & multi-sample capture."""
        with self._state_lock:
            if self._lifecycle_state in ("RECORDING", "SAVING", "ACQUIRING_CAMERA"):
                return self.get_status()
            self._keep_camera_open = True
            self._last_error = None

        try:
            self._ensure_camera_acquired(spawn_worker=True)
            with self._state_lock:
                self._lifecycle_state = "CAMERA_READY"
                self._status_message = "Camera active. Select a label and click Start Recording."
            return self.get_status()
        except (CameraConflictError, CameraError, HandDetectorError, DynamicDatasetError) as exc:
            with self._state_lock:
                self._keep_camera_open = False
                self._lifecycle_state = "ERROR"
                self._last_error = str(exc)
                self._status_message = str(exc)
            raise

    def stop_camera(self) -> DatasetStatusResponse:
        """Stop any active recording, close dataset worker, and release webcam."""
        self._stop_event.set()
        with self._frame_condition:
            self._frame_condition.notify_all()

        with self._state_lock:
            self._keep_camera_open = False
            worker = self._worker
            self._worker = None

        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)

        with self._collector_lock:
            if self.ai_engine.dynamic_collector.is_recording:
                self.ai_engine.dynamic_collector.cancel_recording()

        try:
            if self.camera_service.owner == "dataset":
                self.camera_service.stop(owner="dataset")
        except CameraConflictError:
            pass

        with self._state_lock:
            self._hand_detected = False
            self._lifecycle_state = "IDLE"
            self._status_message = "Camera stopped"
        self._notify_preview_reset(None)
        return self.get_status()

    def start_recording(
        self,
        label: str,
        spawn_worker: bool = True,
        keep_camera_open: bool = False,
    ) -> DatasetStatusResponse:
        """Start recording a dynamic sample; opens camera first if not already open."""
        collector = self.ai_engine.dynamic_collector
        cleaned = collector.normalize_label(label)

        with self._state_lock:
            if self._lifecycle_state in ("ACQUIRING_CAMERA", "RECORDING", "SAVING"):
                raise DynamicDatasetError(
                    f"Cannot start recording while state is {self._lifecycle_state}."
                )
            # If camera was explicitly opened via start_camera(), keep keeping it open!
            if keep_camera_open:
                self._keep_camera_open = True
            self._active_label = cleaned
            self._last_error = None
            self._last_saved_path = None

        try:
            self._ensure_camera_acquired(spawn_worker=spawn_worker)
            with self._collector_lock:
                collector.start_recording(cleaned)

            with self._state_lock:
                self._lifecycle_state = "RECORDING"
                self._status_message = f"Recording {cleaned}. Perform sign clearly."
            logger.info(
                "Dataset recording started: label=%s, keep_camera_open=%s",
                cleaned,
                self._keep_camera_open,
            )
            return self.get_status()
        except (CameraConflictError, CameraError, HandDetectorError, DynamicDatasetError) as exc:
            logger.warning("Dataset start aborted (%s): %s", type(exc).__name__, exc)
            with self._collector_lock:
                if collector.is_recording:
                    collector.cancel_recording()
            with self._state_lock:
                still_open = self.camera_service.is_running and self.camera_service.owner == "dataset"
                self._lifecycle_state = "CAMERA_READY" if still_open else "ERROR"
                self._last_error = str(exc)
                self._status_message = str(exc)
                if not still_open:
                    self._keep_camera_open = False
                    self._hand_detected = False
            raise

    def stop_recording(self) -> DatasetStatusResponse:
        """Stop recording, validate and save JSON sequence; keep camera open if configured."""
        collector = self.ai_engine.dynamic_collector

        with self._state_lock:
            keep_open = self._keep_camera_open
            if self._lifecycle_state == "RECORDING":
                self._lifecycle_state = "SAVING"
                self._status_message = "Validating and saving sequence..."

        if not keep_open:
            # One-shot mode: stop worker thread and release camera cleanly
            self._stop_event.set()
            with self._frame_condition:
                self._frame_condition.notify_all()
            with self._state_lock:
                worker = self._worker
                self._worker = None
            if worker is not None and worker.is_alive():
                worker.join(timeout=3.0)

        try:
            with self._collector_lock:
                if not collector.is_recording:
                    with self._state_lock:
                        if self._last_error:
                            raise DynamicDatasetError(self._last_error)
                        if self._last_saved_path:
                            self._lifecycle_state = (
                                "CAMERA_READY"
                                if keep_open and self.camera_service.is_running
                                else "IDLE"
                            )
                            return self.get_status()
                saved_path = collector.stop_and_save()
                self._invalidate_stats_cache()

            still_open = keep_open and self.camera_service.is_running
            with self._state_lock:
                self._last_saved_path = str(saved_path)
                self._last_error = None
                self._lifecycle_state = "CAMERA_READY" if still_open else "IDLE"
                self._status_message = f"Saved sample to {saved_path.name}"
            logger.info("Dataset sample saved: path=%s, keep_camera_open=%s", saved_path, keep_open)
        except DynamicDatasetError as exc:
            still_open = keep_open and self.camera_service.is_running
            with self._state_lock:
                self._last_error = str(exc)
                self._lifecycle_state = "CAMERA_READY" if still_open else "ERROR"
                self._status_message = str(exc)
            logger.warning("Dataset save rejected: %s", exc)
            raise
        finally:
            if not keep_open:
                self._hand_detected = False
                try:
                    if self.camera_service.owner == "dataset":
                        self.camera_service.stop(owner="dataset")
                except CameraConflictError:
                    pass
                self._notify_preview_reset(None)

        return self.get_status()

    def cancel_if_active(self) -> None:
        """Abort any active recording and release the camera on shutdown or error."""
        self._stop_event.set()
        with self._frame_condition:
            self._frame_condition.notify_all()

        with self._state_lock:
            self._keep_camera_open = False
            worker = self._worker
            self._worker = None

        if (
            worker is not None
            and worker.is_alive()
            and threading.current_thread() is not worker
        ):
            worker.join(timeout=2.0)

        with self._collector_lock:
            if self.ai_engine.dynamic_collector.is_recording:
                self.ai_engine.dynamic_collector.cancel_recording()

        try:
            if self.camera_service.owner == "dataset":
                self.camera_service.stop(owner="dataset")
        except CameraConflictError:
            pass

        with self._state_lock:
            self._hand_detected = False
            if not self._last_error:
                self._lifecycle_state = "IDLE"
                self._status_message = "Ready"
        self._notify_preview_reset(None)

    def _record_loop(self) -> None:
        detector = self.ai_engine.ensure_hand_detector()
        collector = self.ai_engine.dynamic_collector

        frames_read = 0
        hands_ok = 0
        valid_added = 0
        no_hand_frames = 0
        last_diag_time = time.perf_counter()

        try:
            while not self._stop_event.is_set() and self.camera_service.is_running:
                ok, frame = self.camera_service.read()
                if not ok or frame is None:
                    raise CameraError("Camera frame read returned empty during dataset preview.")
                frames_read += 1

                if self.ai_engine.settings.mirror_camera:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                hands = detector.detect(frame, timestamp_ms=int(now * 1000))
                has_hand = bool(hands)
                if has_hand:
                    hands_ok += 1
                else:
                    no_hand_frames += 1

                with self._state_lock:
                    self._hand_detected = has_hand

                jpeg = self._encode_preview_jpeg(frame, hands)
                if jpeg is not None:
                    self._notify_preview_reset(jpeg)

                should_exit_loop = False
                with self._collector_lock:
                    if collector.is_recording:
                        landmarks = hands[0].landmarks if hands else None
                        added, should_stop, _ = collector.record_landmarks(landmarks, now=now)
                        if added:
                            valid_added += 1

                        if (now - last_diag_time) >= DIAGNOSTIC_LOG_INTERVAL_S:
                            logger.info(
                                "Dataset capture progress: label=%s, read=%d, hand=%d, no_hand=%d, valid_buf=%d, elapsed=%.2fs",
                                collector.active_label,
                                frames_read,
                                hands_ok,
                                no_hand_frames,
                                valid_added,
                                collector.get_elapsed_seconds(now=now),
                            )
                            last_diag_time = now

                        if should_stop:
                            with self._state_lock:
                                keep_open = self._keep_camera_open
                                self._lifecycle_state = "SAVING"
                                self._status_message = "Auto-completing and validating sample..."
                            try:
                                saved_path = collector.stop_and_save()
                                self._invalidate_stats_cache()
                                with self._state_lock:
                                    self._last_saved_path = str(saved_path)
                                    self._last_error = None
                                    self._lifecycle_state = "CAMERA_READY" if keep_open else "IDLE"
                                    self._status_message = f"Saved {saved_path.name}"
                                logger.info(
                                    "Dataset recording auto-saved: path=%s, keep_open=%s",
                                    saved_path,
                                    keep_open,
                                )
                            except DynamicDatasetError as exc:
                                with self._state_lock:
                                    self._last_error = str(exc)
                                    self._lifecycle_state = "CAMERA_READY" if keep_open else "ERROR"
                                    self._status_message = str(exc)
                                logger.warning("Dataset auto-save rejected: %s", exc)
                            valid_added = 0
                            if not keep_open:
                                should_exit_loop = True

                if should_exit_loop or self._stop_event.is_set():
                    break
                time.sleep(0.005)
        except (CameraError, HandDetectorError) as exc:
            logger.warning("Dataset camera worker stopped (%s): %s", type(exc).__name__, exc)
            with self._collector_lock:
                if collector.is_recording:
                    collector.cancel_recording()
            with self._state_lock:
                self._keep_camera_open = False
                self._last_error = str(exc)
                self._lifecycle_state = "ERROR"
                self._status_message = str(exc)
        except Exception as exc:
            logger.exception("Unexpected dataset worker failure: %s", exc)
            with self._collector_lock:
                if collector.is_recording:
                    collector.cancel_recording()
            with self._state_lock:
                self._keep_camera_open = False
                self._last_error = f"Dataset worker error: {exc}"
                self._lifecycle_state = "ERROR"
                self._status_message = self._last_error
        finally:
            self._hand_detected = False
            if not self._stop_event.is_set():
                try:
                    if self.camera_service.owner == "dataset":
                        self.camera_service.stop(owner="dataset")
                except CameraConflictError:
                    pass
                self._notify_preview_reset(None)
            logger.info(
                "Dataset worker finished: read=%d, hand=%d, no_hand=%d",
                frames_read,
                hands_ok,
                no_hand_frames,
            )
