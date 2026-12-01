"""Shared BGR hand-skeleton renderer for preview MJPEG streams."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)
_FINGERTIP_INDICES = frozenset({4, 8, 12, 16, 20})
_TERRACOTTA_BGR = (54, 119, 217)  # #D97736 in BGR
_CREAM_BGR = (237, 241, 243)      # #F3F1ED in BGR
_CHARCOAL_BGR = (21, 22, 23)      # #171615 in BGR


def _extract_xy_points(
    raw_landmarks: Sequence[Any], width: int, height: int
) -> list[Optional[tuple[int, int]]]:
    points: list[Optional[tuple[int, int]]] = []
    for lm in raw_landmarks:
        if hasattr(lm, "x") and hasattr(lm, "y"):
            x_norm, y_norm = float(lm.x), float(lm.y)
        elif isinstance(lm, (tuple, list, np.ndarray)) and len(lm) >= 2:
            x_norm, y_norm = float(lm[0]), float(lm[1])
        else:
            points.append(None)
            continue
        px = max(0, min(width - 1, int(round(x_norm * width))))
        py = max(0, min(height - 1, int(round(y_norm * height))))
        points.append((px, py))
    return points


def draw_hand_skeleton_bgr(
    frame_bgr: np.ndarray, hands_or_landmarks: Sequence[Any]
) -> np.ndarray:
    """Draw 21-point hand skeletons onto a copy of ``frame_bgr``.

    Accepts either ``DetectedHand`` instances (with a ``.landmarks`` attribute)
    or raw sequences of normalized ``(x, y)`` landmark coordinates.
    """
    if frame_bgr is None or frame_bgr.size == 0 or not hands_or_landmarks:
        return frame_bgr

    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    for item in hands_or_landmarks:
        raw_landmarks = (
            getattr(item, "landmarks", None)
            if hasattr(item, "landmarks")
            else item
        )
        if not raw_landmarks:
            continue
        points = _extract_xy_points(raw_landmarks, width, height)

        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                pt_a = points[start_idx]
                pt_b = points[end_idx]
                if pt_a is not None and pt_b is not None:
                    cv2.line(canvas, pt_a, pt_b, _TERRACOTTA_BGR, 2, cv2.LINE_AA)

        for idx, pt in enumerate(points):
            if pt is None:
                continue
            is_tip = idx in _FINGERTIP_INDICES
            radius = 5 if is_tip else 4
            fill = _CREAM_BGR if is_tip else _TERRACOTTA_BGR
            cv2.circle(canvas, pt, radius + 1, _CHARCOAL_BGR, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, radius, fill, -1, cv2.LINE_AA)

    return canvas
