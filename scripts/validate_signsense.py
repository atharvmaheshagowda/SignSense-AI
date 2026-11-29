"""Structured Phase 7.5 end-to-end validation and benchmark script for SignSense AI."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_by_session import analyze_session_coverage, evaluate_held_out_session
from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.dataset_collector import DEFAULT_DATASET_PATH
from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_DATA_DIR
from src.dynamic_sign_recognizer import DynamicSignRecognizer
from src.hand_detector import HandDetector
from src.landmark_features import NUM_FEATURES
from src.mode_manager import ModeManager, SignMode
from src.motion_detector import MotionConfig, MotionDetector
from src.sign_recognizer import (
    DuplicateSignGuard,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
)
from src.speech import SpeechManager
from src.ui import RecognitionSession


def _make_landmarks(offset: float = 0.0) -> list[tuple[float, float, float]]:
    return [(offset + 0.02 * i, 0.01 * i, 0.0) for i in range(21)]


def run_validation(include_webcam: bool = True, webcam_frames: int = 30) -> Dict[str, Any]:
    """Execute automated validation checks and real hardware benchmarks."""
    results: Dict[str, Any] = {"checks": {}, "benchmarks": {}, "session_evaluation": {}}

    # 1. Static recognition + latency + uncertain threshold
    static_rec = SignRecognizer()
    sample_features: List[tuple[str, np.ndarray]] = []
    with DEFAULT_DATASET_PATH.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)  # header
        for idx, row in enumerate(reader):
            if idx % 250 == 0:
                sample_features.append((row[0], np.asarray(row[1:], dtype=np.float64)))
    static_latencies = []
    static_correct = 0
    for expected, feat in sample_features:
        t0 = time.perf_counter()
        pred = static_rec.predict_features(feat)
        static_latencies.append((time.perf_counter() - t0) * 1000.0)
        if pred.raw_label == expected:
            static_correct += 1
    results["checks"]["static_recognition"] = {
        "passed": static_correct == len(sample_features),
        "samples_checked": len(sample_features),
        "correct": static_correct,
    }
    results["benchmarks"]["static_inference_ms"] = {
        "avg": round(float(np.mean(static_latencies)), 2),
        "max": round(float(np.max(static_latencies)), 2),
    }

    # 2. Dynamic recognition + NO_SIGN suppression + uncertain + latency
    dyn_rec = DynamicSignRecognizer()
    dyn_latencies = []
    dyn_checks = {}
    for label in ("HELLO", "THANK_YOU", "NO_SIGN"):
        sample_file = sorted((DEFAULT_DYNAMIC_DATA_DIR / label).glob("*.json"))[0]
        frames = json.loads(sample_file.read_text(encoding="utf-8"))["frames"]
        dyn_rec.reset()
        for f in frames:
            dyn_rec.sequence_buffer.add_frame(f)
        if not dyn_latencies:
            dyn_rec.predict_sequence()  # Warm up tf.function graph once
        t0 = time.perf_counter()
        pred = dyn_rec.predict_sequence()
        dyn_latencies.append((time.perf_counter() - t0) * 1000.0)
        dyn_checks[label] = {
            "label": pred.label,
            "raw_label": pred.raw_label,
            "is_confident": pred.is_confident,
            "score": round(float(pred.score or 0.0), 4),
        }
    results["checks"]["dynamic_recognition_and_no_sign"] = {
        "passed": (
            dyn_checks["NO_SIGN"]["label"] == "NO_SIGN"
            and dyn_checks["NO_SIGN"]["is_confident"] is False
            and dyn_checks["HELLO"]["is_confident"] is True
        ),
        "details": dyn_checks,
    }
    results["benchmarks"]["dynamic_inference_ms"] = {
        "avg": round(float(np.mean(dyn_latencies)), 2),
        "max": round(float(np.max(dyn_latencies)), 2),
    }

    # 3. Auto mode routing + stationary word sign behavior
    auto_mgr = ModeManager(
        initial_mode=SignMode.AUTO,
        motion_detector=MotionDetector(MotionConfig(cooldown_seconds=0.5)),
    )
    stationary_states = [
        auto_mgr.update(_make_landmarks(0.0), timestamp=0.1 * i).active_mode.value
        for i in range(6)
    ]
    moving_states = [
        auto_mgr.update(_make_landmarks(0.1 * (i + 1)), timestamp=1.0 + 0.1 * i).active_mode.value
        for i in range(6)
    ]
    results["checks"]["auto_mode_routing"] = {
        "passed": all(m == "STATIC" for m in stationary_states) and ("DYNAMIC" in moving_states),
        "stationary_word_routed_to": stationary_states[-1],
        "moving_sign_routed_to": moving_states[-1],
        "note": "Stationary ASL signs with minimal motion route to STATIC in AUTO mode; use manual DYNAMIC mode for stationary words.",
    }

    # 4. Duplicate prevention & intentional re-signing
    guard = DuplicateSignGuard(cooldown_seconds=1.0)
    first = guard.should_accept("HELLO", now=1.0)
    held = guard.should_accept("HELLO", now=2.5)
    guard.notify_reset()
    resigned = guard.should_accept("HELLO", now=2.6)
    results["checks"]["duplicate_prevention"] = {
        "passed": first is True and held is False and resigned is True,
    }

    # 5. Mixed sentence construction
    sb = SentenceBuilder()
    sb.append_letter("H")
    sb.append_letter("I")
    sb.append_word("HELLO")
    sb.append_word("NO_SIGN")  # must be suppressed
    sb.append_letter("A")
    mixed = sb.text
    sb.undo()
    after_undo = sb.text
    sb.clear()
    results["checks"]["sentence_builder"] = {
        "passed": mixed == "HI HELLO A" and after_undo == "HI HELLO" and sb.text == "",
        "mixed_output": mixed,
    }

    # 6. Offline speech & cancellation
    spoken: List[str] = []
    stopped: List[bool] = []
    speech = SpeechManager(
        speak_fn=lambda txt: (spoken.append(txt), time.sleep(0.02))[0],
        stop_fn=lambda: stopped.append(True),
    )
    filtered_no_sign = speech.speak("NO_SIGN")
    queued_hello = speech.speak("HELLO")
    speech._queue.join()
    speech.stop()
    speech.shutdown()
    results["checks"]["offline_speech"] = {
        "passed": (filtered_no_sign is False) and queued_hello and (spoken == ["HELLO"]) and bool(stopped),
    }

    # 7. Camera loss, recovery & clean shutdown (mocked loss -> recovery)
    with patch("src.ui.initialize_camera") as mock_init, patch("src.ui.read_frame") as mock_read, patch("src.ui.release_camera"):
        cap_obj = MagicMock()
        cap_obj.isOpened.return_value = True
        mock_init.return_value = cap_obj
        mock_read.side_effect = [(False, None), (True, np.zeros((480, 640, 3), dtype=np.uint8))]
        mock_det = MagicMock()
        mock_det.detect.return_value = []
        sess = RecognitionSession(
            recognizer=static_rec,
            detector=mock_det,
            dynamic_recognizer=dyn_rec,
            speech_manager=SpeechManager(speak_fn=lambda _t: None),
        )
        sess.start_camera()
        lost_raised = False
        try:
            sess.process_next_frame()
        except CameraError:
            lost_raised = True
        sess.stop_camera()
        sess.start_camera()  # recovery
        recovered_state = sess.process_next_frame()
        sess.shutdown()
        results["checks"]["camera_loss_and_recovery"] = {
            "passed": lost_raised and recovered_state is not None and not sess.is_running,
        }

    # 8. Live webcam + MediaPipe + end-to-end latency benchmark
    if include_webcam:
        detector = HandDetector(max_num_hands=2)
        cap = initialize_camera(0)
        e2e_latencies = []
        frame_times = []
        try:
            t_prev = time.perf_counter()
            for _ in range(webcam_frames):
                t0 = time.perf_counter()
                ok, frame = read_frame(cap)
                if not ok or frame is None:
                    raise CameraError("Webcam read failed during validation.")
                frame = cv2.flip(frame, 1)
                hands = detector.detect(frame, timestamp_ms=int(time.perf_counter() * 1000))
                if hands:
                    static_rec.predict_landmarks(hands[0].landmarks)
                t1 = time.perf_counter()
                e2e_latencies.append((t1 - t0) * 1000.0)
                if t1 > t_prev:
                    frame_times.append(1.0 / (t1 - t_prev))
                t_prev = t1
        finally:
            detector.close()
            release_camera(cap)

        results["benchmarks"]["live_webcam"] = {
            "frames_measured": len(e2e_latencies),
            "avg_fps": round(float(np.mean(frame_times)), 2) if frame_times else 0.0,
            "avg_e2e_ms": round(float(np.mean(e2e_latencies)), 2) if e2e_latencies else 0.0,
            "max_e2e_ms": round(float(np.max(e2e_latencies)), 2) if e2e_latencies else 0.0,
        }

    # 9. Session-based evaluation check
    coverage = analyze_session_coverage(DEFAULT_DYNAMIC_DATA_DIR)
    session_eval = evaluate_held_out_session(DEFAULT_DYNAMIC_DATA_DIR)
    results["session_evaluation"] = {
        "reliable_session_evaluation": coverage["reliable_session_evaluation"],
        "sessions": coverage["sessions"],
        "labels_by_session": coverage["labels_by_session"],
        "reason": coverage["reason"],
        "evaluation_result": session_eval,
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 7.5 SignSense AI validation.")
    parser.add_argument("--skip-webcam", action="store_true")
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()

    out = run_validation(include_webcam=not args.skip_webcam, webcam_frames=args.frames)
    print(json.dumps(out, indent=2))
