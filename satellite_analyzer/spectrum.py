from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class SpectrumEstimation:
    mean_rgb: Tuple[float, float, float]
    cct_k: Optional[float]
    led_likeness: float  # 0..1 heuristic


def _estimate_cct_from_rgb(mean_rgb: Tuple[float, float, float]) -> Optional[float]:
    # Simple Robertson-like approximation via McCamy's formula
    r, g, b = mean_rgb
    if (r + g + b) <= 1e-6:
        return None
    # Convert sRGB to XYZ (approx; assume linearized already is fine here)
    # We roughly gamma-correct
    srgb = np.array([r, g, b], dtype=np.float64) / 255.0
    def inv_gamma(u: np.ndarray) -> np.ndarray:
        return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)
    rgb_lin = inv_gamma(srgb)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    X, Y, Z = M @ rgb_lin
    denom = (X + Y + Z)
    if denom <= 1e-12:
        return None
    x, y = X / denom, Y / denom
    n = (x - 0.3320) / (0.1858 - y + 1e-12)
    cct = 449.0 * n ** 3 + 3525.0 * n ** 2 + 6823.3 * n + 5520.33
    if not np.isfinite(cct):
        return None
    return float(np.clip(cct, 1000.0, 20000.0))


def _led_likeness(mean_rgb: Tuple[float, float, float]) -> float:
    # Heuristic: LED often has high blue/red vs green balance, sharp peaks unseen in RGB,
    # but we approximate: compute chroma and distance from neutral daylight locus.
    r, g, b = [x / 255.0 for x in mean_rgb]
    total = r + g + b + 1e-6
    rn, gn, bn = r / total, g / total, b / total
    # Distance from approx daylight chromaticity (rn~0.33, gn~0.33)
    dist = np.hypot(rn - 0.33, gn - 0.33)
    # More blue skew increases LED-likeness
    blue_bias = max(0.0, bn - 0.33)
    score = np.clip(0.5 * dist + 0.8 * blue_bias, 0.0, 1.0)
    return float(score)


def estimate_spectrum(image_bgr: np.ndarray, mask: np.ndarray) -> SpectrumEstimation:
    masked = cv2.bitwise_and(image_bgr, image_bgr, mask=mask)
    mean_bgr = cv2.mean(masked, mask=mask)[:3]
    # Convert to RGB order
    mean_rgb = (float(mean_bgr[2]), float(mean_bgr[1]), float(mean_bgr[0]))
    cct = _estimate_cct_from_rgb(mean_rgb)
    led_like = _led_likeness(mean_rgb)
    return SpectrumEstimation(mean_rgb=mean_rgb, cct_k=cct, led_likeness=led_like)


