"""Entry point for Phase 5: real-time offline ASL sign recognition."""

from __future__ import annotations

import sys
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.hand_detector import DetectedHand, HandDetector, HandDetectorError
from src.sign_recognizer import (
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)

WINDOW_TITLE = "AI Sign Language Detector - Live Recognition"


def _format_score(prediction: Optional[PredictionResult]) -> str:
    if prediction is None or prediction.score is None:
        return "Score: -"
    if prediction.score_type == "probability":
        return f"Confidence: {prediction.score * 100.0:.1f}%"
    if prediction.score_type == "decision_score":
        return f"Decision Score: {prediction.score:.2f}"
    return "Score: -"


def draw_overlay(
    frame: np.ndarray,
    fps: float,
    hands: Sequence[DetectedHand],
    prediction: Optional[PredictionResult],
    stable_label: Optional[str],
    sentence_text: str,
) -> None:
    """Draw FPS, hand status, predictions, confidence, text buffer, and controls."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 175), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    hand_status = (
        f"Hand Detected ({hands[0].handedness})" if hands else "No hand detected"
    )
    hand_color = (0, 255, 255) if hands else (0, 140, 255)

    pred_text = prediction.label if prediction is not None else "-"
    pred_color = (0, 165, 255) if pred_text == "Uncertain" else (255, 255, 255)
    stable_text = stable_label if stable_label is not None else "-"

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Status: {hand_status}",
        (15, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        hand_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Predicted: {pred_text}   |   {_format_score(prediction)}",
        (15, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        pred_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Stable Sign: {stable_text}",
        (15, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if stable_label else (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Text: {sentence_text[-38:]}_",
        (15, 162),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 42), (frame.shape[1], h), (20, 20, 20), -1)
    cv2.putText(
        frame,
        "SPACE: Add  |  BACKSPACE: Delete  |  ENTER: Space  |  C: Clear  |  Q: Exit",
        (12, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def main(camera_index: int = 0) -> int:
    """Run live webcam sign language recognition and exit safely on 'Q'."""
    cap = None
    detector: Optional[HandDetector] = None

    try:
        recognizer = SignRecognizer()
        smoother = PredictionSmoother(window_size=8, min_consensus=5)
        sentence_builder = SentenceBuilder()
        detector = HandDetector(max_num_hands=2)
        cap = initialize_camera(camera_index=camera_index)
    except (SignRecognizerError, HandDetectorError, CameraError) as exc:
        print(f"Initialization error: {exc}", file=sys.stderr)
        if detector is not None:
            detector.close()
        release_camera(cap)
        return 1

    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            success, frame = read_frame(cap)
            if not success or frame is None:
                print("Failed to read frame from webcam. Exiting.", file=sys.stderr)
                return 1

            frame = cv2.flip(frame, 1)

            current_time = time.perf_counter()
            elapsed = current_time - prev_time
            if elapsed > 0:
                fps = 1.0 / elapsed
            prev_time = current_time

            hands = detector.detect(frame, timestamp_ms=int(current_time * 1000))
            detector.draw_landmarks(frame, hands)

            prediction: Optional[PredictionResult] = None
            if hands:
                try:
                    prediction = recognizer.predict_landmarks(hands[0].landmarks)
                    stable_label = smoother.update(prediction.label)
                except SignRecognizerError:
                    stable_label = smoother.update(None)
            else:
                stable_label = smoother.update(None)

            draw_overlay(
                frame=frame,
                fps=fps,
                hands=hands,
                prediction=prediction,
                stable_label=stable_label,
                sentence_text=sentence_builder.text,
            )
            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                sentence_builder.append_letter(stable_label)
            elif key == 8:  # BACKSPACE
                sentence_builder.backspace()
            elif key in (10, 13):  # ENTER
                sentence_builder.insert_space()
            elif key in (ord("c"), ord("C")):
                sentence_builder.clear()
    except KeyboardInterrupt:
        pass
    finally:
        if detector is not None:
            detector.close()
        release_camera(cap)

    return 0


if __name__ == "__main__":
    sys.exit(main())
