"""Interactive webcam application to collect labeled ASL hand landmark samples."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.dataset_collector import (
    DEFAULT_DATASET_PATH,
    DatasetCollector,
    DatasetCollectorError,
)
from src.hand_detector import HandDetector, HandDetectorError
from src.landmark_features import ASL_STATIC_CLASSES

WINDOW_TITLE = "AI Sign Language Detector - Dataset Collector"
COOLDOWN_SECONDS = 1.5
CAPTURE_INTERVAL_SECONDS = 0.15


def draw_collector_ui(
    frame: np.ndarray,
    selected_class: str,
    collector: DatasetCollector,
    status_text: str,
    status_color: tuple[int, int, int],
    notice_text: str = "",
) -> None:
    """Render collection progress, class counts, status, and keyboard controls."""
    class_count = collector.get_count(selected_class)
    total = collector.total_samples
    target_total = collector.target_total_samples
    pct = (total / target_total * 100.0) if target_total > 0 else 0.0

    # Semi-transparent top banner for readability
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 145), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(
        frame,
        f"Selected Class: {selected_class}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Class Samples: {class_count} / {collector.target_per_class}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0) if class_count >= collector.target_per_class else (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Overall Progress: {total} / {target_total} ({pct:.1f}%)",
        (15, 97),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Status: {status_text}",
        (15, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
        cv2.LINE_AA,
    )

    if notice_text:
        cv2.putText(
            frame,
            notice_text,
            (15, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    # Bottom controls bar
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 55), (frame.shape[1], h), (20, 20, 20), -1)
    cv2.putText(
        frame,
        "Keys: [A-Y / Shift+Q / TAB] Select Class  |  [SPACE] Start/Pause  |  [q / ESC] Exit",
        (12, h - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def run_collector(
    csv_path: Path = DEFAULT_DATASET_PATH,
    camera_index: int = 0,
    target_per_class: int = 250,
) -> int:
    """Run the interactive webcam dataset collection loop."""
    cap = None
    detector: Optional[HandDetector] = None

    try:
        detector = HandDetector(max_num_hands=1)
        collector = DatasetCollector(
            csv_path=csv_path,
            detector=detector,
            target_per_class=target_per_class,
        )
        cap = initialize_camera(camera_index=camera_index)
    except (HandDetectorError, DatasetCollectorError, CameraError) as exc:
        print(f"Initialization error: {exc}", file=sys.stderr)
        if detector is not None:
            detector.close()
        release_camera(cap)
        return 1

    class_index = 0
    selected_class = ASL_STATIC_CLASSES[class_index]
    collecting = False
    cooldown_until = 0.0
    last_capture_time = 0.0
    notice_text = ""
    notice_until = 0.0

    try:
        while True:
            success, frame = read_frame(cap)
            if not success or frame is None:
                print("Failed to read frame from webcam. Exiting.", file=sys.stderr)
                return 1

            frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            hands = detector.detect(frame, timestamp_ms=int(now * 1000))
            detector.draw_landmarks(frame, hands)

            if now > notice_until:
                notice_text = ""

            if collector.is_class_complete(selected_class):
                if collecting:
                    collecting = False
                    notice_text = f"Class '{selected_class}' reached {collector.target_per_class} samples!"
                    notice_until = now + 3.0
                status_text = "CLASS COMPLETE"
                status_color = (0, 255, 0)
            elif collecting:
                if now < cooldown_until:
                    remaining = cooldown_until - now
                    status_text = f"COOLDOWN ({remaining:.1f}s)"
                    status_color = (0, 215, 255)
                elif not hands:
                    status_text = "COLLECTING - No hand detected"
                    status_color = (0, 140, 255)
                else:
                    status_text = "COLLECTING"
                    status_color = (0, 255, 0)
                    if (now - last_capture_time) >= CAPTURE_INTERVAL_SECONDS:
                        saved, _, err = collector.collect_from_frame(
                            frame,
                            selected_class,
                            timestamp_ms=int(now * 1000),
                        )
                        if saved:
                            last_capture_time = now
                            if collector.is_class_complete(selected_class):
                                collecting = False
                                notice_text = f"Class '{selected_class}' complete!"
                                notice_until = now + 3.0
                        elif err:
                            notice_text = err
                            notice_until = now + 1.5
            else:
                status_text = "PAUSED" if hands else "PAUSED (No hand detected)"
                status_color = (200, 200, 200)

            draw_collector_ui(
                frame=frame,
                selected_class=selected_class,
                collector=collector,
                status_text=status_text,
                status_color=status_color,
                notice_text=notice_text,
            )
            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # lowercase 'q' or ESC exits safely
                break
            if key == ord(" "):
                if collector.is_class_complete(selected_class):
                    collecting = False
                    notice_text = f"Class '{selected_class}' is already at target ({collector.target_per_class})."
                    notice_until = now + 2.5
                else:
                    collecting = not collecting
                    if collecting:
                        cooldown_until = now + COOLDOWN_SECONDS
            elif key == 9:  # TAB cycles to next supported class (including Q)
                class_index = (class_index + 1) % len(ASL_STATIC_CLASSES)
                selected_class = ASL_STATIC_CLASSES[class_index]
                if collecting:
                    cooldown_until = now + COOLDOWN_SECONDS
            elif key != 255:
                ch = chr(key)
                if ch.isalpha():
                    upper = ch.upper()
                    if upper in ("J", "Z"):
                        notice_text = f"Class '{upper}' is excluded (requires motion)."
                        notice_until = now + 2.5
                    elif upper in ASL_STATIC_CLASSES:
                        selected_class = upper
                        class_index = ASL_STATIC_CLASSES.index(upper)
                        if collecting:
                            cooldown_until = now + COOLDOWN_SECONDS
    except KeyboardInterrupt:
        pass
    finally:
        if detector is not None:
            detector.close()
        release_camera(cap)

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect ASL landmark dataset via webcam.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to output CSV file (default: data/raw/landmarks.csv).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=250,
        help="Target samples per class (default: 250).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_collector(
            csv_path=args.csv,
            camera_index=args.camera,
            target_per_class=args.target,
        )
    )
