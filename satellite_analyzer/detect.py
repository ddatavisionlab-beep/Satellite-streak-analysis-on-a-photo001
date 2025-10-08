from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class StreakDetection:
    line_points: Tuple[Tuple[int, int], Tuple[int, int]]  # (x1,y1),(x2,y2)
    mask: np.ndarray  # binary mask of the streak region
    length_px: float


def _preprocess(gray: np.ndarray) -> np.ndarray:
    # Denoise and enhance edges
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # Adaptive threshold for bright streaks over varying backgrounds
    thr = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -5
    )
    # Morphological opening to remove stars/noise, then closing to connect streak
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def detect_streak(image_bgr: np.ndarray) -> Optional[StreakDetection]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    proc = _preprocess(gray)

    edges = cv2.Canny(proc, 50, 150, apertureSize=3, L2gradient=True)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=max(30, int(0.05 * max(image_bgr.shape[:2]))),
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return None

    # Choose the longest line as the satellite streak candidate
    best = None
    best_len = -1.0
    for l in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, l.tolist())
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length > best_len:
            best_len = length
            best = (x1, y1, x2, y2)

    if best is None:
        return None

    x1, y1, x2, y2 = best

    # Build a mask around the detected line using a width proportional to image size
    mask = np.zeros_like(gray, dtype=np.uint8)
    thickness = max(2, int(0.006 * max(image_bgr.shape[:2])))
    cv2.line(mask, (x1, y1), (x2, y2), color=255, thickness=thickness)

    return StreakDetection(line_points=((x1, y1), (x2, y2)), mask=mask, length_px=best_len)


