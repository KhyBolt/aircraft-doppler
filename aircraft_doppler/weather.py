"""Optional historical NOAA GFS profiles, served by Open-Meteo.

Wind is a vector *toward* the direction of travel, in local east/north/up.
A column is a spatial approximation, not an observation at the microphone.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException, IncompleteRead
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator


_SOURCE = "https://historical-forecast-api.open-meteo.com/v1/forecast?"
_LEVELS = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100)
_LIMIT = 2**20


def hourly_variables():
    surface = ["temperature_2m", "wind_speed_10m", "wind_direction_10m"]
    fields = ("temperature", "wind_speed", "wind_direction", "geopotential_height")
    return surface + [f"{var}_{level}hPa" for level in _LEVELS for var in fields]


@dataclass
class Atmosphere:
    time_s: np.ndarray
    height_m: np.ndarray
    means: np.ndarray

    def __post_init__(self):
        self._sample = RegularGridInterpolator((self.time_s, self.height_m), self.means)

    def path_mean(self, time_s, height_m):
        """Mean sound speed and wind along a straight path to ground level."""
        # Unused tails of long CSV tracks can extend beyond the search window.
        t = np.clip(time_s, self.time_s[0], self.time_s[-1])
        h = np.clip(height_m, self.height_m[0], self.height_m[-1])
        c, east, north = self._sample((t, h)).T
        return c, np.column_stack((east, north, np.zeros_like(east)))

    @classmethod
    def from_hourly(cls, data, center, epoch, start, end):
        """Validate coverage and units before integrating any profile."""
        try:
            hourly, units = data["hourly"], data["hourly_units"]
            dx = (data["longitude"]-center[1]+180) % 360-180
            dy = data["latitude"]-center[0]
            if not math.hypot(dx*math.cos(math.radians(center[0])), dy) <= .5:
                raise ValueError("Weather grid point is outside the requested region")
            times = np.array([datetime.strptime(t, "%Y-%m-%dT%H:%M").replace(
                tzinfo=timezone.utc).timestamp() for t in hourly["time"]])
            if (data["utc_offset_seconds"] != 0 or len(times) < 2 or np.any(np.diff(times) != 3600)
                    or times[0] > start or times[-1] < end):
                raise ValueError("Weather data must cover the whole search at hourly UTC intervals")
            surface = float(data["elevation"])
            if not -500 <= surface <= 9000:
                raise ValueError("Invalid weather grid elevation")

            def values(field, unit, lo, hi):
                x = np.asarray(hourly[field], float)
                if (x.shape != times.shape or units[field] != unit
                        or not np.all((lo <= x) & (x <= hi))):
                    raise ValueError(f"Missing or invalid weather values or units for {field}")
                return x

            columns = []
            for level in (None, *_LEVELS):
                suffix = f"_{level}hPa"
                z = (values("geopotential_height"+suffix, "m", -1000, 20000)-surface
                     if level else np.zeros_like(times))
                temp = values("temperature"+(suffix if level else "_2m"), "°C", -110, 65)
                speed = values("wind_speed"+(suffix if level else "_10m"), "m/s", 0, 175)
                bearing = np.deg2rad(values("wind_direction"+(suffix if level else "_10m"), "°", 0, 360))
                c = np.sqrt(1.4*287.05*(temp+273.15))
                columns.append(np.column_stack((z, c, -speed*np.sin(bearing), -speed*np.cos(bearing))))
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid or incomplete Open-Meteo hourly profile") from exc
        if np.any(np.diff(np.stack(columns[1:])[:, :, 0], axis=0) <= 0):
            raise ValueError("Weather pressure levels must increase in height")
        # The integral divided by height gives the mean along the ray.
        # Interpolate vectors, so 359° and 1° do not average to a southerly wind.
        heights = np.arange(0., 20001., 50.)
        profiles = []
        for column in np.stack(columns, axis=1):
            z, *components = column[column[:, 0] >= 0].T
            sample = np.column_stack([np.interp(heights, z, v) for v in components])
            means = cumulative_trapezoid(sample, heights, axis=0)/heights[1:, None]
            profiles.append(np.vstack((sample[0], means)))
        return cls(times-epoch, heights, np.asarray(profiles))


def _download_profile(url, deadline):
    """Retry an interrupted connection once within the original search budget."""
    for attempt in range(2):
        timeout = 20 if deadline is None else min(20, deadline-perf_counter())
        if timeout <= 0:
            raise ValueError("No time left for the requested weather lookup")
        try:
            with urlopen(url, timeout=timeout) as response:
                return response.read(_LIMIT+1)
        except (OSError, HTTPException) as error:
            reason = getattr(error, "reason", error)
            if not attempt and isinstance(reason, (TimeoutError, ConnectionResetError, IncompleteRead)):
                continue
            raise ValueError("Historical GFS weather unavailable. Retry, supply saved --weather JSON "
                             "or omit --weather to run the still-air model.") from error


def fetch_weather(source, center, epoch, start, end, destination, deadline=None):
    """Only 'auto' contacts Open-Meteo. Saved JSON replays entirely offline."""
    if source == "auto":
        if end-start > 30*3600:
            raise ValueError("Automatic weather lookup supports at most 30 hours")
        params = {"latitude": round(center[0], 2), "longitude": round(center[1], 2),
                  "start_date": datetime.fromtimestamp(start, timezone.utc).date().isoformat(),
                  "end_date": datetime.fromtimestamp(math.ceil(end/3600)*3600, timezone.utc).date().isoformat(),
                  "hourly": ",".join(hourly_variables()), "models": "gfs_global", "wind_speed_unit": "ms"}
        raw = _download_profile(_SOURCE + urlencode(params), deadline)
    else:
        with Path(source).open("rb") as stream:
            raw = stream.read(_LIMIT+1)
    if len(raw) > _LIMIT:
        raise ValueError("Weather file exceeds 1 MiB")
    air = Atmosphere.from_hourly(json.loads(raw), center, epoch, start, end)
    with Path(destination).open("xb") as stream:
        stream.write(raw)
    return air
