"""Optional ground height for a flat search area."""
from http.client import HTTPException
from importlib.resources import files
import json
import math
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

_SOURCE = "https://api.open-meteo.com/v1/elevation?"
_CREDIT = ("Copernicus DEM GLO-90 via Open-Meteo (https://open-meteo.com/en/docs/elevation-api), "
           "CC BY 4.0. Geoid correction from NGA EGM2008.")


def geoid_offset_m(lat, lon):
    """Bilinear geoid height above WGS84, from half-degree EGM2008 nodes in decimetres."""
    with files(__package__).joinpath("egm2008.npy").open("rb") as stream:
        grid = np.load(stream, allow_pickle=False)
    row, column = 2*(90-lat), 2*(180+lon)
    i, j = int(row), int(column)
    cols = [j % 720, (j+1) % 720]
    upper, lower = grid[i, cols], grid[min(i+1, 360), cols]
    west, east = upper + (row-i)*(lower-upper)
    return float((west+(column-j)*(east-west))/10)


def fetch_height(center, width_km, deadline):
    """Sample the rounded center and the middle of each quadrant in one request."""
    lat, lon = (round(value, 2) for value in center[:2])
    dy = width_km/(4*111.2)
    dx = dy/max(.001, math.cos(math.radians(lat)))
    points = [(lat, lon)] + [
        (round(max(-90., min(90., lat+y)), 2), round((lon+x+180) % 360 - 180, 2))
        for y in (-dy, dy) for x in (-dx, dx)
    ]
    params = {k: ",".join(f"{p[i]:.2f}" for p in points) for i, k in enumerate(("latitude", "longitude"))}
    timeout = min(20, deadline-perf_counter())
    if timeout <= 0:
        raise ValueError("No time left to retrieve terrain height")
    try:
        with urlopen(_SOURCE + urlencode(params, safe=","), timeout=timeout) as response:
            data = response.read(4097)
    except (OSError, HTTPException) as error:
        if isinstance(error, HTTPError) and error.code == 429:
            raise ValueError("Open-Meteo's elevation request limit was reached") from error
        raise ValueError("Could not retrieve terrain height from Open-Meteo") from error
    try:
        samples = json.loads(data)["elevation"]
        if (len(data) > 4096 or not isinstance(samples, list) or len(samples) != len(points)
                or any(type(z) not in (float, int) or not -500 <= z <= 9000 for z in samples)):
            raise ValueError
    except (KeyError, TypeError, ValueError, RecursionError) as error:
        raise ValueError("Open-Meteo returned invalid terrain heights") from error
    offset = geoid_offset_m(lat, lon)
    # Ellipsoidal height = orthometric height + geoid undulation.
    return {"status": "loaded", "attribution": _CREDIT, "sample_lat_lon": points,
            "elevation_m": samples, "geoid_offset_m": round(offset, 3),
            "height_ellipsoid_m": round(float(np.median(samples))+offset)}
