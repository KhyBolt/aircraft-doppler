"""Adapt local media and normalized WGS84 tracks to the guarded solver."""

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.linalg import solveh_banded

from . import __version__
from .archive import ArchiveError, ArchiveTimeout, fetch_regional_tracks
from .elevation import fetch_height
from .io import load_tracks
from .physics import geodetic_to_ecef
from .result_map import diagnostic_candidate, read_scored_grids, write_evaluated_grid, write_result_map
from .weather import fetch_weather
from .wide import BudgetExceeded, CLOCK_HALF_S, EDGE_M, SOUND_MPS, _sha256, infer

# Include tracks emitted before sound reached the recorder and sample endpoints
# across UTC boundaries. This is a query margin, not a guaranteed listening radius.
ARCHIVE_PRE_ROLL_S = 180
ARCHIVE_POST_ROLL_S = 15


def _unrecorded_interval(epoch, first_duration, clip_gap, clock_radius):
    """Keep both verification clocks, sound travel and interpolation context."""
    # The challenge with separate clocks ranges twice as far as the fit.
    # Keep a further three minutes of reports on either side of the gap.
    padding = 2 * clock_radius + ARCHIVE_PRE_ROLL_S
    start = epoch + first_duration + padding
    end = epoch + clip_gap - padding
    return (start, end) if end > start else None


def _adjust_positions(times, points, velocities):
    """Blend positions and measured displacement without filling gaps.

    For each reliable interval, penalize (x[i+1]-x[i])/dt differing
    from its mean reported velocity, in addition to the squared position
    errors. Only neighboring points interact, giving a tridiagonal solve.
    """
    if velocities is None:
        return points, 0
    dt = np.diff(times)
    mean = .5*(velocities[1:]+velocities[:-1])
    error = np.linalg.norm(np.diff(points, axis=0)/dt[:, None]-mean, axis=1)
    # Weight a 1 m/s error like an 8 m position error. Reduce the influence
    # of inconsistent telemetry above 2 m/s and ignore it entirely at 8 m/s.
    valid = error < 8.
    if not valid.any():
        return points, 0
    weight = np.where(valid, 8.**2 * 2./np.maximum(error, 2.), 0.)
    diagonal = weight/dt**2
    system = np.zeros((2, len(times)))
    system[0] = 1.
    system[0, 1:] += diagonal
    system[0, :-1] += diagonal
    system[1, :-1] = -diagonal
    rhs = points.copy()
    shift = np.nan_to_num(mean)*(weight/dt)[:, None]
    rhs[1:] += shift
    rhs[:-1] -= shift
    return solveh_banded(system, rhs, lower=True), int(valid.sum())


def _utc(value, option="--start-utc"):
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{option} must be an ISO 8601 timestamp with a timezone, such as 2024-04-07T16:34:18Z") from error
    if stamp.tzinfo is None:
        raise ValueError(f"{option} must include a timezone (for example Z or +00:00)")
    return stamp.astimezone(timezone.utc)


def _local_frame(area_center):
    lat, lon, height = area_center
    origin = geodetic_to_ecef(lat, lon, height)
    a, b = np.deg2rad([lat, lon])
    enu = np.array([[-np.sin(b), np.cos(b), 0],
                    [-np.sin(a)*np.cos(b), -np.sin(a)*np.sin(b), np.cos(a)],
                    [np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), np.sin(a)]])
    return origin, enu


def _lat_lon(point):
    """Convert a near-surface ECEF point to WGS84 latitude and longitude."""
    x, y, z = np.moveaxis(np.asarray(point), -1, 0)
    p = np.hypot(x, y)
    semi_major = 6378137.
    semi_minor = 6356752.314245
    e2 = 1 - (semi_minor / semi_major)**2
    param = np.arctan2(z * semi_major, p * semi_minor)
    lat = np.arctan2(z + e2*semi_major**2/semi_minor*np.sin(param)**3,
                     p - e2*semi_major*np.cos(param)**3)
    return np.stack((np.rad2deg(lat), np.rad2deg(np.arctan2(y, x))), axis=-1).tolist()


def _guidance(result, max_seconds):
    """Suggest a next step based on the stage reached, without using a rejected point."""
    if result["status"] == "height_unavailable":
        return "Retry or replace auto with an estimated height above the WGS84 ellipsoid in metres."
    if result["status"] == "weather_unavailable":
        return "Retry with matching saved weather or omit --weather to use still air."
    if result["status"] == "archive_no_tracks":
        return "Check the recording date and area, or supply a regional flight CSV with --tracks."
    if result["status"] == "timed_out":
        if max_seconds < 540:
            return "The search stopped before verification finished. Try a new folder with --max-seconds 540."
        return "The search did not finish. Narrow the area or start time if you know them more precisely."
    if result["status"] != "abstained":
        return None
    if result["ridges_detected"] == 0:
        return "Try a recording with two distinct flyovers where you can hear the pitch drop as each plane passes."
    if result["ridges_detected"] == 1:
        return "Include a second clear flyover recorded from the same spot. Keep the original timing."
    if result["diagnostic_candidate"] is None:
        return "Check the time zone, recording start and flight coverage for both passes."
    return "The best fit did not pass verification. Check the timing and try another pair of flyovers."


def locate_recording(audio, tracks, start_utc, area_center, output, *, channel=None, max_seconds=120,
                     published_reference=None, second_audio=None, clip_gap_s=None,
                     area_width_km=2 * EDGE_M // 1000, time_radius_s=CLOCK_HALF_S, save_tracks=False,
                     weather=None, workers=1, second_start_utc=None, progress=None):
    """Run the guarded profile on one recording or two timed clips."""
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("--max-seconds must be positive and finite")
    deadline = perf_counter() + max_seconds
    if not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("--workers must be a whole number from 1 to 16")
    if tracks is not None and save_tracks:
        raise ValueError("--save-tracks only applies to automatic flight lookup")
    anchor = _utc(start_utc)
    if second_start_utc is not None:
        if second_audio is None:
            raise ValueError("--second-start-utc requires --second-audio")
        if clip_gap_s is not None:
            raise ValueError("Use just one of --second-start-utc and --clip-gap-s")
        clip_gap_s = (_utc(second_start_utc, "--second-start-utc") - anchor).total_seconds()
        if clip_gap_s <= 0:
            raise ValueError("--second-start-utc must be later than --start-utc")
    if second_audio is None and clip_gap_s is not None:
        raise ValueError("--clip-gap-s requires --second-audio")
    if second_audio is not None and (clip_gap_s is None or not np.isfinite(clip_gap_s) or clip_gap_s <= 0):
        raise ValueError("--second-audio requires a positive, finite --clip-gap-s")
    if not isinstance(area_width_km, int) or not 1 <= area_width_km <= 30:
        raise ValueError("--area-width-km must be a whole number from 1 to 30")
    if not isinstance(time_radius_s, int) or not 1 <= time_radius_s <= 3600:
        raise ValueError("--time-radius-s must be a whole number from 1 to 3600")
    edge_m = area_width_km * 500
    lat, lon, height = area_center
    terrain = {"status": "not_requested"} if height == "auto" else None
    # The initial frame also lets us draw the area if no flyover is heard.
    # A search with automatic height must first obtain its terrain estimate.
    area_center = (float(lat), float(lon), 0. if terrain is not None else float(height))
    origin, enu = _local_frame(area_center)
    if published_reference is not None:
        # Validate before running; this point is never used by the solver.
        geodetic_to_ecef(*published_reference, area_center[2])

    def to_lat_lon(points):
        return _lat_lon(np.asarray(points) @ enu + origin)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory")

    catalogue = []
    track_geometry = {}
    archive_info = {"source": "local_csv" if tracks is not None else "adsb.lol", "status": "not_requested"}
    conditions = {"model": "still_air", "sound_speed_mps": SOUND_MPS} if weather is None else {
        "model": "NOAA GFS", "source": "Open-Meteo" if weather == "auto" else "local_json",
        "status": "not_requested"}

    if tracks is not None:
        if progress:
            progress("Reading saved flight tracks...")
        catalogue, frame = load_tracks(tracks, return_frame=True)
        if frame != "ecef":
            raise ValueError("--tracks must supply WGS84 latitude, longitude, and altitude_ellipsoid_m")
        archive_info["status"] = "loaded"

    def retrieve(report):
        nonlocal catalogue, area_center, origin, enu
        duration = report["recording_duration_s"] if second_audio is None else (
            clip_gap_s + report["clip_durations_s"][1])
        start = anchor.timestamp() - time_radius_s - ARCHIVE_PRE_ROLL_S
        stop = anchor.timestamp() + duration + time_radius_s + ARCHIVE_POST_ROLL_S
        if tracks is None:
            if progress:
                progress("Downloading regional flight history...")
            archive_info.update(requested_start_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                                requested_end_utc=datetime.fromtimestamp(stop, timezone.utc).isoformat())
            save_csv = output / "tracks.csv" if save_tracks else None
            gap = None
            if second_audio is not None:
                gap = _unrecorded_interval(anchor.timestamp(), report["clip_durations_s"][0],
                                           clip_gap_s, time_radius_s)
            try:
                catalogue, audit = fetch_regional_tracks(area_center, area_width_km, start, stop,
                                                         deadline=deadline, save_csv=save_csv, skip_interval=gap)
            except ArchiveError as error:
                status = "archive_timeout" if isinstance(error, ArchiveTimeout) else "archive_unavailable"
                archive_info["status"] = status
                reason = str(error).rstrip(".") + "."
                if "--tracks" not in reason:
                    reason += " Rerun with a local --tracks CSV to work offline."
                report.update(status=status, abstention_reasons=[reason])
                return None
            archive_info.update(audit=audit, status="loaded" if catalogue else "archive_no_tracks")
            if not catalogue:
                return None
            if save_csv is not None:
                archive_info.update(saved_csv=save_csv.name, saved_csv_sha256=_sha256(save_csv))

        if terrain is not None:
            if progress:
                progress("Estimating ground height...")
            try:
                terrain.update(fetch_height(area_center, area_width_km, deadline))
            except (OSError, ValueError) as error:
                terrain["status"] = "unavailable"
                report.update(status="height_unavailable", abstention_reasons=[str(error)])
                return None
            area_center = (*area_center[:2], float(terrain["height_ellipsoid_m"]))
            origin, enu = _local_frame(area_center)

        local = []
        digest = sha256()
        adjusted = 0
        for track in catalogue:
            points = (track.xyz - origin) @ enu.T
            times = track.t - anchor.timestamp()
            digest.update(json.dumps([track.flight_id, track.aircraft_id, len(times)]).encode())
            digest.update(np.column_stack((times, points)).astype("<f8").tobytes())
            velocity = track.observed_velocity
            if velocity is not None:
                digest.update(velocity.astype("<f8").tobytes())
                velocity = velocity @ enu.T
            points, count = _adjust_positions(times, points, velocity)
            adjusted += count
            # Differentiating a spline through quantized ADS-B positions
            # amplifies metre-scale jitter into large apparent pitch changes.
            # Regularize each segment independently, before looking at fits.
            if len(times) >= 5:
                # Spline penalties in s³, checked by predicting withheld
                # reports. Coarse heights need more smoothing without rates.
                penalties = (10.,)*3 if count else (20., 20., 75.)
                points = np.column_stack([
                    make_smoothing_spline(times, x, lam=penalty)(times)
                    for x, penalty in zip(points.T, penalties, strict=True)
                ])
            local.append(replace(track, t=times, xyz=points, observed_velocity=None))
            track_geometry[track.flight_id] = (points, track.t[0], track.t[-1])
        archive_info["velocity_supported_intervals"] = adjusted
        report["inputs_sha256"]["tracks"] = digest.hexdigest()
        atmosphere = None
        if weather is not None:
            if progress:
                progress("Downloading wind and temperature..." if weather == "auto" else "Reading saved weather...")
            saved = output / "weather.json"
            try:
                atmosphere = fetch_weather(weather, area_center, anchor.timestamp(), start, stop, saved, deadline)
            except (OSError, ValueError) as error:
                conditions["status"] = "unavailable"
                report.update(status="weather_unavailable", abstention_reasons=[str(error)])
                return None
            conditions.update(status="loaded", saved_json=saved.name, sha256=_sha256(saved),
                              attribution="Open-Meteo (https://open-meteo.com/), CC BY 4.0")
        if progress:
            progress(f"Checking the audio against {len(local)} flight segments...")
        return local, atmosphere

    with TemporaryDirectory(prefix="aircraft-doppler-") as scratch:
        guarded = Path(scratch) / "guarded"
        if progress:
            progress("Listening for flyovers...")
        try:
            fit = infer(audio, None, None, guarded, hardened=True, channel=channel,
                        deadline=deadline, field_detection=True, second_audio_path=second_audio,
                        clip_gap_s=clip_gap_s, edge_m=edge_m, clock_half_s=time_radius_s,
                        tracks_provider=retrieve, workers=workers)
        except BudgetExceeded as error:
            partial = guarded / "inference.json"
            fit = (json.loads(partial.read_text(encoding="utf-8")) if partial.is_file()
                   else {"status": "timed_out", "abstention_reasons": [str(error)]})
        grids = read_scored_grids(guarded)

    ridges = fit.get("audio_only_detection", fit.get("audio_audit", {}).get("accepted", []))
    used = {item.get("channel", 0) for item in ridges}
    result = {
        "status": fit["status"] if fit["status"].startswith(("archive_", "weather_", "height_")) or fit["status"] == "timed_out" else "abstained",
        "supplied_start_utc": anchor.isoformat(),
        "version": __version__,
        "profile": fit.get("profile"),
        "clock_half_width_s": time_radius_s,
        "area_center_lat_lon_ellipsoid_m": list(area_center),
        "area_width_m": 2 * edge_m,
        "channel": next(iter(used)) if len(used) == 1 else channel,
        "recording_duration_s": fit.get("recording_duration_s"),
        "ridges_detected": None if fit["status"] == "timed_out" and "audio_audit" not in fit else len(ridges),
        "track_segments": len(catalogue),
        "flight_data": archive_info,
        "atmosphere": conditions,
        "abstention_reasons": fit.get("abstention_reasons", []),
    }
    if terrain is not None:
        result["terrain"] = terrain
        if terrain["status"] != "loaded":
            result["area_center_lat_lon_ellipsoid_m"][2] = None
    if "inputs_sha256" in fit:
        result["input_sha256"] = {"audio": fit["inputs_sha256"]["wav"]}
        if tracks is not None:
            result["input_sha256"]["tracks"] = _sha256(Path(tracks))
        elif "tracks" in fit["inputs_sha256"]:
            result["input_sha256"]["normalized_archive_tracks"] = fit["inputs_sha256"]["tracks"]
        if "second_wav" in fit["inputs_sha256"]:
            result["input_sha256"]["second_audio"] = fit["inputs_sha256"]["second_wav"]
    if second_audio is not None:
        result["clip_start_gap_s"] = clip_gap_s
        result["clip_durations_s"] = fit.get("clip_durations_s")
        if result["clip_durations_s"]:
            result["recording_span_s"] = clip_gap_s + result["clip_durations_s"][1]
    if fit["status"] == "supported_in_this_fixture":
        point = np.asarray(fit["estimated_xyz_m"])
        result.update({
            "status": "supported_under_model",
            "evidence_grade": fit["evidence_grade"],
            "estimated_lat_lon": _lat_lon(point @ enu + origin),
            "estimated_enu_m": point.tolist(),
            "estimated_pair": fit["estimated_pair"].split("|"),
            "estimated_audio_start_utc": datetime.fromtimestamp(
                anchor.timestamp() + fit["estimated_clock_offset_s"], timezone.utc).isoformat(),
        })
    result["diagnostic_candidate"] = diagnostic_candidate(
        fit.get("best_fit_diagnostic"), to_lat_lon, result["status"])
    if result["status"].startswith(("archive_", "weather_", "height_")):
        result["outcome"] = result["status"]
    elif result["status"] == "timed_out":
        result["outcome"] = "time_budget_reached"
    elif result["status"] == "supported_under_model":
        result["outcome"] = "estimate_supported"
    elif result["diagnostic_candidate"] is not None:
        result["outcome"] = "candidate_found"
    elif result["ridges_detected"] == 0:
        result["outcome"] = "no_supported_ridge"
    else:
        result["outcome"] = "no_candidate"
    advice = _guidance(result, max_seconds)
    if advice:
        result["guidance"] = advice
    if "audio_audit" in fit:
        result["audio_audit"] = fit["audio_audit"]
    if "stability" in fit:
        result["stability"] = fit["stability"]
    if "corroboration_observations" in fit:
        result["verification"] = {
            "settings": fit["corroboration_settings"],
            "observations": fit["corroboration_observations"],
            "matched_passes": fit.get("corroboration", []),
        }
    if "audit" in fit:
        archive_info["excluded_segments"] = fit["audit"].get("excluded_segments", 0)
        result["search"] = {**fit["audit"], "time_step_s": fit["settings"]["clock_global_step_s"]}
        for key in ("near_best_grid", "retained_pair_count", "pair_gap_hz2", "pair_ambiguous"):
            if key in fit:
                result["search"][key] = fit[key]
        if "best_fit_diagnostic" in fit:
            result["search"]["per_pass_rmse_hz"] = fit["best_fit_diagnostic"]["per_event_rmse_hz"]
            result["search"]["candidate_clock_offset_s"] = fit["best_fit_diagnostic"]["clock_offset_s"]
    with (output / "inference.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    write_evaluated_grid(output / "evaluated-grid.json", grids, result)
    write_result_map(output / "result-map.html", result, fit, grids, track_geometry, to_lat_lon,
                     published_reference=published_reference)
    return result
