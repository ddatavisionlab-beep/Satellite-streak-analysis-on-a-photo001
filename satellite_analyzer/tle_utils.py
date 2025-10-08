from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84


@dataclass
class RangeSpeed:
    range_km: float
    ground_speed_km_s: float


def load_satellite_from_tle_file(tle_path: str) -> EarthSatellite:
    with open(tle_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError("TLE file must contain at least two non-empty lines")
    # If name present, allow 3-line TLE
    if len(lines) >= 3 and len(lines[0]) and not lines[0].startswith("1 "):
        name, l1, l2 = lines[0], lines[1], lines[2]
        sat = EarthSatellite(l1, l2, name)
    else:
        l1, l2 = lines[0], lines[1]
        sat = EarthSatellite(l1, l2)
    return sat


def compute_range_and_speed(
    sat: EarthSatellite,
    obs_lat: float,
    obs_lon: float,
    obs_elev_m: float,
    when: datetime,
) -> Optional[RangeSpeed]:
    ts = load.timescale()
    t = ts.from_datetime(when)
    observer = wgs84.latlon(obs_lat, obs_lon, elevation_m=obs_elev_m)

    sat_pos = sat.at(t)
    obs_pos = observer.at(t)

    difference = sat_pos - obs_pos
    topocentric = difference.frame_latlon(observer)

    # Range in km
    rng_km = float(np.linalg.norm(difference.distance().km))

    # Approx ground speed from subsequent sample (finite diff)
    t2 = ts.from_datetime(when) + (1.0 / 86400.0)  # +1 second
    sat_pos2 = sat.at(t2)
    diff2 = sat_pos2 - obs_pos
    dr_km = float(np.linalg.norm(diff2.distance().km) - np.linalg.norm(difference.distance().km))
    # This is not exact ground speed; a rough estimate of radial change per second
    # For better speed, project to local ENU or compute angular rate; keep simple here
    ground_speed_km_s = abs(dr_km)
    return RangeSpeed(range_km=rng_km, ground_speed_km_s=ground_speed_km_s)


