from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class StreakMetrics:
    length_px: float
    area_px: int
    mean_bgr: Tuple[float, float, float]
    sum_brightness: float
    angular_speed_arcsec_per_s: Optional[float]


def compute_metrics(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    length_px: float,
    exposure_s: Optional[float],
    arcsec_per_px: Optional[float],
) -> StreakMetrics:
    masked = cv2.bitwise_and(image_bgr, image_bgr, mask=mask)
    area_px = int(cv2.countNonZero(mask))

    # Mean color along streak
    mean_bgr = tuple(float(x) for x in cv2.mean(masked, mask=mask)[:3])

    # Integrated brightness: sum of grayscale within mask
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    sum_brightness = float(np.sum(gray) / 255.0)

    angular_speed = None
    if exposure_s and exposure_s > 0 and arcsec_per_px and arcsec_per_px > 0:
        # Apparent angular speed ~ length / exposure * scale
        angular_speed = float((length_px * arcsec_per_px) / exposure_s)

    return StreakMetrics(
        length_px=float(length_px),
        area_px=area_px,
        mean_bgr=(mean_bgr[0], mean_bgr[1], mean_bgr[2]),
        sum_brightness=sum_brightness,
        angular_speed_arcsec_per_s=angular_speed,
    )


