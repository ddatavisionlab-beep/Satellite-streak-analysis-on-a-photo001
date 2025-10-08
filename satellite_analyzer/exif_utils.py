from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ExifTags


def _rational_to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        # Pillow can return tuples for rationals or its own IFDRational type
        if isinstance(value, tuple) and len(value) == 2:
            num, den = value
            den = float(den) if den else 1.0
            return float(num) / den
        # IFDRational has numerator/denominator
        num = getattr(value, "numerator", None)
        den = getattr(value, "denominator", None)
        if num is not None and den is not None:
            den = float(den) if den else 1.0
            return float(num) / den
        return float(value)
    except Exception:
        return None


def _get_exif_dict(pil_image: Image.Image) -> Dict[str, Any]:
    exif_raw = getattr(pil_image, "_getexif", lambda: None)()
    if not exif_raw:
        return {}
    tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif_raw.items()}
    return tag_map


def read_image_with_exif(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    pil_img = Image.open(path).convert("RGB")
    exif = _get_exif_dict(pil_img)
    # OpenCV expects BGR
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return img_bgr, exif


def extract_params_from_exif(
    exif: Dict[str, Any]
) -> Tuple[Optional[float], Optional[float], Optional[datetime]]:
    exposure_seconds: Optional[float] = None
    focal_length_mm: Optional[float] = None
    dt: Optional[datetime] = None

    # Exposure time
    exposure_raw = exif.get("ExposureTime") or exif.get("ShutterSpeedValue")
    exposure_seconds = _rational_to_float(exposure_raw)

    # Focal length
    focal_raw = exif.get("FocalLength")
    focal_length_mm = _rational_to_float(focal_raw)

    # Date/time
    dt_str = exif.get("DateTimeOriginal") or exif.get("DateTime")
    if dt_str:
        # EXIF format: "YYYY:MM:DD HH:MM:SS"
        try:
            dt = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
        except Exception:
            dt = None

    return exposure_seconds, focal_length_mm, dt


def estimate_pixel_scale_arcsec_per_pixel(
    focal_length_mm: Optional[float],
    sensor_width_mm: Optional[float],
    image_width_px: int,
) -> Optional[float]:
    if focal_length_mm is None or sensor_width_mm is None or image_width_px <= 0:
        return None
    pixel_size_mm = sensor_width_mm / float(image_width_px)
    # 206265 arcsec in a radian
    arcsec_per_pixel = 206265.0 * (pixel_size_mm / focal_length_mm)
    if not np.isfinite(arcsec_per_pixel) or arcsec_per_pixel <= 0:
        return None
    return float(arcsec_per_pixel)


