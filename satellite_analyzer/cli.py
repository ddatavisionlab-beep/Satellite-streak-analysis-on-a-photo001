from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

from .detect import detect_streak
from .exif_utils import (
    estimate_pixel_scale_arcsec_per_pixel,
    extract_params_from_exif,
    read_image_with_exif,
)
from .metrics import compute_metrics
from .spectrum import estimate_spectrum
from .tle_utils import compute_range_and_speed, load_satellite_from_tle_file


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect a satellite streak on a photo and compute metrics"
    )
    p.add_argument("--image", required=True, help="Path to input image")
    p.add_argument(
        "--sensor-width-mm",
        type=float,
        default=None,
        help="Sensor width in millimeters (used for pixel scale)",
    )
    p.add_argument("--tle-file", default=None, help="Path to TLE file")
    p.add_argument("--lat", type=float, default=None, help="Observer latitude")
    p.add_argument("--lon", type=float, default=None, help="Observer longitude")
    p.add_argument("--elev-m", type=float, default=0.0, help="Observer elevation (m)")
    p.add_argument(
        "--timestamp",
        default=None,
        help="ISO8601 timestamp (e.g., 2025-10-08T21:00:05); EXIF used if omitted",
    )
    p.add_argument("--output-json", default=None, help="Output JSON path")
    p.add_argument("--output-overlay", default=None, help="Output overlay image path")
    return p.parse_args()


def _overlay_and_save(image_bgr, line_points, out_path: Path) -> None:
    (x1, y1), (x2, y2) = line_points
    overlay = image_bgr.copy()
    cv2.line(overlay, (x1, y1), (x2, y2), color=(0, 0, 255), thickness=2)
    cv2.imwrite(str(out_path), overlay)


def _parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def main() -> None:
    args = _parse_args()
    img_path = Path(args.image)
    image_bgr, exif = read_image_with_exif(str(img_path))

    exposure_s, focal_mm, exif_dt = extract_params_from_exif(exif)
    timestamp = _parse_dt(args.timestamp) or exif_dt

    arcsec_per_px = estimate_pixel_scale_arcsec_per_pixel(
        focal_length_mm=focal_mm,
        sensor_width_mm=args.sensor_width_mm,
        image_width_px=image_bgr.shape[1],
    )

    detection = detect_streak(image_bgr)
    if detection is None:
        result = {
            "image": str(img_path),
            "detected": False,
            "message": "No streak detected",
        }
        out_json = Path(args.output_json) if args.output_json else img_path.with_suffix(".json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return

    metrics = compute_metrics(
        image_bgr=image_bgr,
        mask=detection.mask,
        length_px=detection.length_px,
        exposure_s=exposure_s,
        arcsec_per_px=arcsec_per_px,
    )

    spectrum = estimate_spectrum(image_bgr, detection.mask)

    tle_info = None
    if args.tle_file and args.lat is not None and args.lon is not None and timestamp is not None:
        try:
            sat = load_satellite_from_tle_file(args.tle_file)
            rs = compute_range_and_speed(
                sat,
                obs_lat=args.lat,
                obs_lon=args.lon,
                obs_elev_m=float(args.elev_m or 0.0),
                when=timestamp,
            )
            tle_info = {
                "range_km": rs.range_km,
                "ground_speed_km_s": rs.ground_speed_km_s,
            }
        except Exception as e:
            tle_info = {"error": str(e)}

    result = {
        "image": str(img_path),
        "detected": True,
        "line_points": {
            "x1": detection.line_points[0][0],
            "y1": detection.line_points[0][1],
            "x2": detection.line_points[1][0],
            "y2": detection.line_points[1][1],
        },
        "length_px": detection.length_px,
        "exposure_s": exposure_s,
        "focal_length_mm": focal_mm,
        "timestamp": timestamp.isoformat() if timestamp else None,
        "pixel_scale_arcsec_per_px": arcsec_per_px,
        "metrics": {
            "area_px": metrics.area_px,
            "mean_bgr": metrics.mean_bgr,
            "sum_brightness": metrics.sum_brightness,
            "angular_speed_arcsec_per_s": metrics.angular_speed_arcsec_per_s,
        },
        "spectrum": {
            "mean_rgb": spectrum.mean_rgb,
            "cct_k": spectrum.cct_k,
            "led_likeness": spectrum.led_likeness,
        },
        "tle": tle_info,
    }

    out_json = Path(args.output_json) if args.output_json else img_path.with_suffix(".json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    out_overlay = (
        Path(args.output_overlay)
        if args.output_overlay
        else img_path.with_name(img_path.stem + "_overlay.jpg")
    )
    _overlay_and_save(image_bgr, detection.line_points, out_overlay)


if __name__ == "__main__":
    main()


