"""Bounded historical ADS-B lookup for local, consented recording analysis.

The public adsb.exposed staging index receives only an approximate area and
UTC interval, never the recording, sound observations or an aircraft ID.
https://github.com/ClickHouse/adsb.exposed#data-source
"""
from collections import defaultdict
import csv
from datetime import date, datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from .physics import Track, geodetic_to_ecef


_ENDPOINT = "https://kvzqttvc2n.eu-west-1.aws.clickhouse-staging.com/?"
_EARTH_RADIUS_M = 6_371_008.8
_TRACK_PADDING_M = 30_000
_WEB_MERCATOR_LIMIT = 85.05112878
_UINT32_MAX = (1 << 32) - 1
_TILE_SHIFT = 23
_FIRST_YEAR = 2023
_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_MAX_SPAN_MS = 30 * _HOUR_MS
_ROW_LIMIT = 50_000
_TOTAL_ROW_LIMIT = 250_000
_MAX_BYTES = 8 * 1024**2
_MAX_QUERIES = 64
_IO_TIMEOUT_S = 12
_MAX_GAP_S = 15
_MAX_CHECKED_GAP_S = 20
_MIN_SAMPLE_SPACING_S = 2
_MAX_SPEED_MPS = 343.0
# readsb database exclusion bits: military (1), privacy address (4), LADD (8).
_EXCLUDED_AIRCRAFT = 13
_SOURCE = "adsb.lol"
_POSITION_SOURCE = "adsb_icao"
_ICAO = re.compile(r"[0-9a-f]{6}", re.IGNORECASE)


class ArchiveError(ValueError):
    """Historical catalogue request failed or could not guarantee completeness."""


class ArchiveTimeout(ArchiveError):
    """Archive I/O or the caller's wall-clock budget expired."""


class _Truncated(Exception):
    """Split the query interval rather than using an incomplete response."""


def _seconds_left(deadline):
    if deadline is None:
        return _IO_TIMEOUT_S
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise ArchiveTimeout("Historical flight lookup exceeded the time budget")
    return min(remaining, _IO_TIMEOUT_S)


def _bounds(area_center, area_width_km):
    """Cover the local grid and approach/departure tracks around it."""
    lat, lon, height = area_center
    if not all(map(math.isfinite, (lat, lon, height, area_width_km))) or not -180 <= lon <= 180:
        raise ArchiveError("Invalid regional archive search coordinates")
    if not 1 <= area_width_km <= 30:
        raise ArchiveError("Historical flight lookup requires an area between 1 and 30 km wide")
    radius = _TRACK_PADDING_M + math.sqrt(2) * area_width_km * 500
    delta_lat = math.degrees(radius / _EARTH_RADIUS_M)
    south, north = lat - delta_lat, lat + delta_lat
    if south <= -_WEB_MERCATOR_LIMIT or north >= _WEB_MERCATOR_LIMIT:
        raise ArchiveError("The historical index does not cover this polar search area; supply --tracks")
    delta_lon = delta_lat / math.cos(math.radians(max(abs(south), abs(north))))
    west, east = lon - delta_lon, lon + delta_lon
    if west < -180:
        return ((west + 360, south, 180, north), (-180, south, east, north))
    if east > 180:
        return ((west, south, 180, north), (-180, south, east - 360, north))
    return ((west, south, east, north),)


def _morton(x, y):
    return sum((((x >> bit) & 1) << (2 * bit)) | (((y >> bit) & 1) << (2 * bit + 1))
               for bit in range(32))


def _x(lon):
    return min(_UINT32_MAX, max(0, int(_UINT32_MAX * ((lon + 180) / 360))))


def _y(lat):
    scaled = .5 - math.log(math.tan(math.radians((lat + 90) / 2))) / (2 * math.pi)
    return min(_UINT32_MAX, max(0, int(_UINT32_MAX * scaled)))


def _spatial_clause(box):
    west, south, east, north = box
    x_lo, x_hi = _x(west), _x(east)
    y_lo, y_hi = _y(north), _y(south)
    # Morton ranges cover all intersecting index tiles; the exact box below
    # removes overfetch. Keep both predicates for ClickHouse primary-key pruning.
    prefix = [_morton(x << _TILE_SHIFT, y << _TILE_SHIFT)
              for x in range(x_lo >> _TILE_SHIFT, (x_hi >> _TILE_SHIFT) + 1)
              for y in range(y_lo >> _TILE_SHIFT, (y_hi >> _TILE_SHIFT) + 1)]
    tile_size = 1 << (2 * _TILE_SHIFT)
    ranges = " OR ".join(f"mortonEncode(mercator_x,mercator_y) BETWEEN {p} AND {p + tile_size - 1}"
                          for p in prefix)
    return (f"(mercator_x BETWEEN {x_lo} AND {x_hi} AND mercator_y BETWEEN {y_lo} AND {y_hi}"
            f" AND lon BETWEEN {west:.8f} AND {east:.8f} AND lat BETWEEN {south:.8f} AND {north:.8f}"
            f" AND ({ranges}))")


def _legacy_day(day: date) -> bool:
    # Before ClickHouse/adsb.exposed@bc6a87f the index had no provider
    # column. Its other feed sampled the 1st of each month. Never infer a
    # provider on those mixed days, or after the schema change.
    return date(_FIRST_YEAR, 1, 1) <= day < date(2024, 4, 21) and day.day != 1


def _query(left_ms, right_ms, spatial):
    day = datetime.fromtimestamp(left_ms / 1000, timezone.utc).date()
    provider = f"IN ('{_SOURCE}', '')" if _legacy_day(day) else f"= '{_SOURCE}'"
    return f"""SELECT icao, toUnixTimestamp64Milli(time), lat, lon, geometric_altitude, flags, dbFlags, data_source, source,
ground_speed, track_degrees, vertical_rate
FROM planes_mercator WHERE date = toDate('{day}')
AND time >= fromUnixTimestamp64Milli({left_ms}, 'UTC')
AND time < fromUnixTimestamp64Milli({right_ms}, 'UTC')
AND data_source {provider} AND source = '{_POSITION_SOURCE}'
AND bitAnd(flags, 1) = 0 AND bitAnd(dbFlags, {_EXCLUDED_AIRCRAFT}) = 0
AND ({spatial})
ORDER BY time, icao, lat, lon, geometric_altitude, flags
LIMIT {_ROW_LIMIT} FORMAT JSONCompact"""


def _fetch(query, deadline):
    url = _ENDPOINT + urlencode({"user": "website", "query": query, "wait_end_of_query": "1"})
    for attempt in range(2):
        try:
            with urlopen(url, timeout=_seconds_left(deadline)) as response:
                body = bytearray()
                while True:
                    _seconds_left(deadline)
                    chunk = response.read1(64 * 1024)
                    if not chunk:
                        break
                    body.extend(chunk)
                    if len(body) > _MAX_BYTES:
                        raise _Truncated
                _seconds_left(deadline)
            payload = json.loads(body)
            if not isinstance(payload, dict) or "exception" in payload:
                raise ArchiveError("The historical flight archive returned a query error")
            rows = payload.get("data")
            if not isinstance(rows, list) or payload.get("rows") != len(rows):
                raise ArchiveError("The historical flight archive returned an incomplete response")
            if len(rows) >= _ROW_LIMIT:
                raise _Truncated
            return rows
        except HTTPError as exc:
            exc.close()
            if exc.code in (502, 503, 504) and attempt == 0:
                continue
            raise ArchiveError(f"The historical flight archive is unavailable (HTTP {exc.code})") from exc
        except (OSError, HTTPException) as exc:
            if attempt == 0:
                continue
            cause = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(cause, TimeoutError):
                raise ArchiveTimeout("The historical flight archive did not respond in time") from exc
            raise ArchiveError("Could not connect to the historical flight archive") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ArchiveError("The historical flight archive returned invalid or incomplete JSON") from exc


def _utc_limits(start, end):
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ArchiveError("Historical flight lookup needs a finite UTC start and end")
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    if start < datetime(_FIRST_YEAR, 1, 1, tzinfo=timezone.utc).timestamp() or end > midnight.timestamp():
        raise ArchiveError(f"Historical flight lookup needs a completed UTC day from {_FIRST_YEAR} onward; supply --tracks for other dates")
    left, right = math.floor(start * 1000), math.ceil(end * 1000)
    if right - left > _MAX_SPAN_MS:
        raise ArchiveError("Historical flight lookup is limited to 30 hours; narrow the capture window or supply --tracks")
    return left, right


def _parse_row(row, left_ms, right_ms):
    # Int64 output can be represented as JSON strings by ClickHouse.
    try:
        icao, stamp, lat, lon, altitude, flags, db_flags, provider, source, speed, course, rate = row
        stamp, flags, db_flags = int(stamp), int(flags), int(db_flags)
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ArchiveError("The historical flight archive response schema changed") from exc
    if (not isinstance(icao, str) or not _ICAO.fullmatch(icao) or "000000" == icao
            or source != _POSITION_SOURCE or not left_ms <= stamp < right_ms
            or flags & 1 or db_flags & _EXCLUDED_AIRCRAFT
            or not -90 <= lat <= 90 or not -180 <= lon <= 180):
        return None
    if provider != _SOURCE and not (
            provider == "" and _legacy_day(datetime.fromtimestamp(stamp / 1000, timezone.utc).date())):
        return None
    # The index stores an Int32 and encodes missing geometric_altitude as
    # zero; it cannot be distinguished from real 0 ft. Retain plausible
    # *negative* ellipsoid heights but never fill zero with pressure altitude.
    if altitude is not None:
        try:
            altitude = float(altitude)
        except (TypeError, ValueError, OverflowError):
            altitude = None
    if altitude is None or altitude == 0 or not -2_000 <= altitude <= 70_000:
        altitude = None
    try:
        motion = float(speed), float(course), float(rate)
    except (TypeError, ValueError, OverflowError):
        motion = None
    return icao.lower(), stamp, lat, lon, altitude, bool(flags & 2), motion


def _velocity(motion):
    if motion is None:
        return None
    knots, course, fpm = motion
    # Zero course is ambiguous with a missing field in this index.
    if not (0 < knots < 660 and 0 < course <= 360 and abs(fpm) < 12000):
        return None
    speed = knots * 1852 / 3600
    angle = math.radians(course)
    return speed*math.sin(angle), speed*math.cos(angle), fpm*.3048/60


def _height_resolution(previous, height):
    """Allow one measured height increment for rounding both ends.

    Fine steps are visible in many tracks. Require a recent 25 ft change
    on that grid. For the much larger 100 ft allowance, require two such
    changes and no finer increments anywhere in the window.
    """
    if len(previous) != 4:
        return 0.
    for feet, required in ((100, 2), (25, 1)):
        step = feet*.3048
        levels = [(h-height)/step for h in previous]
        if any(abs(h-round(h)) > 1.e-6 for h in levels):
            continue
        changes = sum(abs(round(a)-round(b)) == 1 for a, b in zip(levels, levels[1:]))
        if changes >= required:
            return step
    return 0.


def _steady_interval(first, second, heights=()) -> bool:
    """Require both independent velocity reports to agree with displacement."""
    t1, lat1, lon1, h1, motion1 = first
    t2, lat2, lon2, h2, motion2 = second
    dt = (t2-t1)/1000
    if not _MAX_GAP_S < dt <= _MAX_CHECKED_GAP_S:
        return False
    v1, v2 = _velocity(motion1), _velocity(motion2)
    if v1 is None or v2 is None or math.dist(v1, v2) > 5:
        return False
    # Resolve short displacements in the local tangent plane. Rate only
    # cross-checks the change in measured geometric height.
    lon_delta = (lon2-lon1+180) % 360 - 180
    east = _EARTH_RADIUS_M*math.radians(lon_delta)*math.cos(math.radians((lat1+lat2)/2))
    north = _EARTH_RADIUS_M*math.radians(lat2-lat1)
    predicted = tuple((a+b)*dt/2 for a, b in zip(v1, v2))
    vertical = max(0., abs(h2-h1-predicted[2])-_height_resolution(heights, h2))
    return math.hypot(east-predicted[0], north-predicted[1], vertical) <= 20


MOTION_COLUMNS = ("ground_speed_kt", "track_deg", "vertical_rate_fpm")


def motion_ecef(lat, lon, motion):
    """Resolve reported ground motion in the local frame at each ADS-B sample."""
    enu = np.array([_velocity(row) or (np.nan,)*3 for row in motion])
    if not np.isfinite(enu).any():
        return None
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    east = np.column_stack((-np.sin(b), np.cos(b), np.zeros_like(b)))
    north = np.column_stack((-np.sin(a)*np.cos(b), -np.sin(a)*np.sin(b), np.cos(a)))
    basis = np.stack([east, north, np.cross(east, north)], axis=1)
    return np.einsum("ij,ijk->ik", enu, basis)


def checked_gap_limit(group, max_gap_s: float) -> float:
    """Recheck long intervals in a saved geographic CSV on every offline replay."""
    if max_gap_s != _MAX_GAP_S or not set(MOTION_COLUMNS).issubset(group):
        return max_gap_s
    gaps = np.flatnonzero(np.diff(group.time_s.to_numpy(dtype=float)) > _MAX_GAP_S)
    if not len(gaps):
        return max_gap_s
    values = group[["time_s", "latitude", "longitude", "altitude_ellipsoid_m", *MOTION_COLUMNS]].to_numpy(float)

    def point(i):
        t, lat, lon, height, *motion = values[i]
        return round(t * 1000), lat, lon, height, motion

    if not all(_steady_interval(point(i), point(i+1), values[max(0, i-3):i+1, 3]) for i in gaps):
        raise ValueError("Flight data gap lacks consistent speed, course and vertical rate. Split this track.")
    return _MAX_CHECKED_GAP_S


def _make_tracks(grouped, audit, deadline, *, save_csv=None):
    tracks = []
    export = []
    for icao, rows in sorted(grouped.items()):
        _seconds_left(deadline)
        aircraft = "F" + sha256(("regional-archive-v1:" + icao).encode()).hexdigest()[:14]
        legs = [[]]
        incomplete = False
        for stamp, samples in sorted(rows.items()):
            choices = {sample[:3] for sample in samples if sample[2] is not None}
            new_leg = any(sample[3] for sample in samples)
            if new_leg and legs[-1]:
                legs.append([])
            if len(choices) > 1:
                audit["conflicting_timestamps"] += 1
                if legs[-1]:
                    legs.append([])
                continue
            if not choices:
                audit["missing_geometry_samples"] += 1
                incomplete = True
                continue
            lat, lon, height = choices.pop()
            motion = next(iter(samples))[4] if len(samples) == 1 else None
            point = stamp, lat, lon, height * .3048, motion
            if legs[-1]:
                previous = legs[-1][-1]
                gap = stamp - previous[0]
                if gap < 1000 * _MIN_SAMPLE_SPACING_S:
                    continue
                if gap > 1000 * _MAX_GAP_S:
                    heights = [row[3] for row in legs[-1][-4:]]
                    if incomplete or not _steady_interval(previous, point, heights):
                        legs.append([])
            legs[-1].append(point)
            incomplete = False
        for index, samples in enumerate(legs, 1):
            _seconds_left(deadline)
            if len(samples) < 4:
                audit["short_segments"] += bool(samples)
                continue
            stamps, lat, lon, height = np.asarray([row[:4] for row in samples]).T
            seconds = stamps / 1000
            track = Track(f"{aircraft}-{index}", seconds, geodetic_to_ecef(lat, lon, height),
                          aircraft_id=aircraft, max_gap_s=_MAX_CHECKED_GAP_S,
                          observed_velocity=motion_ecef(lat, lon, (row[4] for row in samples)))
            probes = np.linspace(seconds[0], seconds[-1], math.ceil(np.ptp(seconds) / .25) + 1)
            if np.any(np.linalg.norm(track.velocity(probes), axis=1) >= _MAX_SPEED_MPS):
                audit["non_subsonic_segments"] += 1
                continue
            audit["motion_checked_intervals"] += int(np.count_nonzero(np.diff(seconds) > _MAX_GAP_S))
            tracks.append(track)
            if save_csv is not None:
                export.extend((track.flight_id, aircraft, t/1000, a, b, h, *(motion or (None,)*3))
                              for t, a, b, h, motion in samples)
    if export:
        _seconds_left(deadline)
        with Path(save_csv).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("flight_id", "aircraft_id", "time_s", "latitude", "longitude",
                             "altitude_ellipsoid_m", *MOTION_COLUMNS))
            writer.writerows(export)
    return sorted(tracks, key=lambda track: track.flight_id)


def fetch_regional_tracks(area_center, area_width_km, start_epoch_s, end_epoch_s, *,
                          deadline=None, save_csv=None, skip_interval=None):
    """Return ECEF tracks and audit for a caller-padded emission interval, or fail closed.

    The staging index can have reception gaps and ingestion lag. Completing
    the query does not guarantee that every audible aircraft was recorded.
    """
    left, right = _utc_limits(start_epoch_s, end_epoch_s)
    intervals = [(left, right)]
    if skip_interval is not None:
        gap_start, gap_end = skip_interval
        if not start_epoch_s < gap_start < gap_end < end_epoch_s:
            raise ArchiveError("The unrecorded interval must lie within the requested time range")
        # Round outward around both recordings. Avoid an extra round trip
        # for short spans and never connect two legs across omitted time.
        finish = math.ceil(gap_start * 1000)
        resume = math.floor(gap_end * 1000)
        if right-left > _HOUR_MS and resume-finish > 1000*_MAX_CHECKED_GAP_S:
            intervals = [(left, finish), (resume, right)]

    def utc(ms):
        return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()

    boxes = _bounds(area_center, area_width_km)
    spatial = " OR ".join(_spatial_clause(box) for box in boxes)
    if deadline is None:
        deadline = perf_counter() + 60
    audit = {"provider": _SOURCE, "index": "adsb.exposed (public staging)",
             "license": "ODbL-1.0", "interval_utc": [utc(left), utc(right)],
             "queried_intervals_utc": [[utc(lo), utc(hi)] for lo, hi in intervals],
             "spatial_bounds_west_south_east_north": [list(box) for box in boxes],
             "height_datum": "WGS84 ellipsoid",
             "queries": 0, "complete_intervals": 0, "empty_intervals": 0, "rows_received": 0,
             "legacy_untagged_rows": 0, "motion_checked_intervals": 0,
             "conflicting_timestamps": 0, "missing_geometry_samples": 0,
             "short_segments": 0, "non_subsonic_segments": 0}
    grouped = defaultdict(lambda: defaultdict(set))

    def collect(lo, hi):
        _seconds_left(deadline)
        audit["queries"] += 1
        if audit["queries"] > _MAX_QUERIES:
            raise ArchiveError("Historical flight lookup reached its query limit; narrow the time or area or supply --tracks")
        try:
            rows = _fetch(_query(lo, hi, spatial), deadline)
        except _Truncated:
            if hi - lo <= 60_000:
                raise ArchiveError("The historical archive could not return a complete interval; narrow the area or supply --tracks") from None
            split = (lo + hi) // 2
            collect(lo, split)
            collect(split, hi)
            return
        audit["complete_intervals"] += 1
        if not rows:
            audit["empty_intervals"] += 1
        audit["rows_received"] += len(rows)
        if audit["rows_received"] > _TOTAL_ROW_LIMIT:
            raise ArchiveError("Historical flight lookup reached its row limit; narrow the time or area or supply --tracks")
        for row in rows:
            parsed = _parse_row(row, lo, hi)
            if parsed is not None:
                audit["legacy_untagged_rows"] += row[7] == ""
                icao, stamp, *sample = parsed
                grouped[icao][stamp].add(tuple(sample))

    for cursor, stop in intervals:
        while cursor < stop:
            end = min(stop, cursor + _HOUR_MS, (cursor // _DAY_MS + 1) * _DAY_MS)
            collect(cursor, end)
            cursor = end
    tracks = _make_tracks(grouped, audit, deadline, save_csv=save_csv)
    _seconds_left(deadline)
    audit["retained_segments"] = len(tracks)
    audit["retained_aircraft"] = len({track.aircraft_id for track in tracks})
    return tracks, audit
