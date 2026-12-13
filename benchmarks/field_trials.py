"""Reproducible waveform trials through the public, offline recording pipeline.

The renderer uses its own continuous trajectories, propagation delay and
geographic conversion. Only the WAV, sparse regional table and broad priors
reach locate_recording. Truth stays in the caller until scoring.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

from aircraft_doppler.intake import locate_recording
from aircraft_doppler.io import read_exact_csv
from aircraft_doppler.weather import hourly_variables


START = "2024-04-07T16:34:18Z"
EPOCH = 1712507658
RATE = 2000
SECONDS = 250
PASSES = ("tone", "overtone", "street", "wind", "drift", "traffic")
CONTROLS = ("ambiguous", "missing", "clock", "single", "motor", "empty")
VARIABLE_PASSES = ("ramp", "mild", "rampwind", "accelerate", "noisy")
VARIABLE_CONTROLS = ("lost", "splice", "broken", "decoys")
REPORT_PASSES = ("tone", "overtone", "turn", "wind", "turnwind", "traffic", "late", "turnlate")
REPORT_CONTROLS = ("missing", "clock", "substitute")
ENGINE_PASSES = ("cruise", "cruise_turn", "power", "power_turn")
ENGINE_CONTROLS = ("cruise_edit", "cruise_substitute", "power_edit", "power_substitute")
POSITIVE_CASES = set(PASSES + VARIABLE_PASSES + REPORT_PASSES + ENGINE_PASSES)
SEEDS = range(200, 220)


def _geographic(points):
    """Convert a synthetic scene tangent to the equator to WGS84."""
    x, y, z = points.T
    radius = np.hypot(x, 6378137.+z)
    lon = np.arctan2(x, 6378137.+z)
    e2 = .00669437999
    lat = np.arctan2(y, radius*(1-e2))
    for _ in range(5):
        n = 6378137./np.sqrt(1-e2*np.sin(lat)**2)
        h = radius/np.cos(lat)-n
        lat = np.arctan2(y, radius*(1-e2*n/(n+h)))
    return np.column_stack((np.rad2deg(lat), np.rad2deg(lon), h))


def _source(seed, scenario):
    """Return the acoustic environment, engine drift and second-pass time change."""
    if scenario not in VARIABLE_PASSES+VARIABLE_CONTROLS:
        slope = .035 if scenario == "drift" else .002
        return scenario, (slope, -slope), 31. if scenario == "clock" else 0.
    kind = {"lost": "missing", "decoys": "missing", "broken": "clock", "splice": "clock",
            "rampwind": "wind", "noisy": "traffic"}.get(scenario, "drift")
    rng = np.random.default_rng(7979+seed)
    slopes = rng.uniform(-.055, .055, 2)
    if scenario == "ramp":
        slopes = np.sign(slopes)*rng.uniform(.015, .055, 2)
    if scenario == "mild":
        slopes[1] = 0.
    if scenario in ("broken", "decoys"):
        slopes *= .05
    gap = rng.choice([-1, 1])*rng.uniform(8., 41.) if kind == "clock" else 0.
    return kind, slopes, gap


def _engine_change(seed, scenario):
    """Give each pass its own slow trend or a smooth change of power."""
    rng = np.random.default_rng([225149, seed])
    direction = np.sign(rng.normal(size=2))
    slopes = rng.uniform(.0005, .005, 2)*direction
    changes = None
    if scenario.startswith("power"):
        slopes = (.002, -.002)
        changes = []
        for _ in range(2):
            center = rng.uniform(-25., 25.)
            seconds = rng.uniform(2., 6.)
            change = rng.choice((-1., 1.))*rng.uniform(.35, 2.75)
            changes.append((center, seconds, change))
    gap = float(rng.choice((-5., 5.))) if scenario.endswith("_edit") else 0.
    return slopes, gap, changes


def _pass_audio(kind, hz, emission, slope, harmonics, modulation):
    envelope = np.exp(-(emission/38)**8)
    phase = 2*np.pi*(hz*emission+.5*slope*emission**2+modulation)
    if harmonics:
        mix = .5+.5*np.tanh(emission/5)
        sound = .044*np.sin(3*phase+.4)+.055*((1-mix)*np.cos(2*phase)+mix*np.sin(4*phase))
    else:
        sound = .048*np.sin(phase)
        if kind != "tone":
            sound += .011*np.cos(2*phase+.3)
    return sound*envelope


def _road_noise(audio, t, rng, traffic):
    for center in (47, 147):
        u = t-center
        stepped = np.where(u < 0, 175, 145)+np.where(u > 28, -21, 0)
        audio += .048*np.cos(np.cumsum(stepped)*(2*np.pi/RATE))*np.exp(-(u/38)**8)
        audio += .049*np.sin(2*np.pi*(105*u+u*u*.64))*np.exp(-(u/25)**4)
    audio[58*RATE:61*RATE] *= .25
    audio[58*RATE:61*RATE] += rng.normal(0, .19, RATE*3)
    if traffic:
        for center in (55., 193.):
            u = t-center
            audio += .06*np.cos(2*np.pi*(174*u-8*np.sqrt(15**2+u*u)))*np.exp(-(u/39)**4)


def _route(seconds, mid, base, velocity, acceleration):
    u = (seconds-mid)[:, None]
    return base+u*velocity+.5*u*u*acceleration


def _substitute(seed, track):
    """Nearby traffic following the same general course as an unlisted flight."""
    rng = np.random.default_rng(seed+4545)
    direction = rng.uniform(-np.pi, np.pi)
    offset = rng.uniform(400, 1800)*np.array([np.sin(direction), np.cos(direction)])
    dt = track[:, 0]-track[:, 0].mean()
    # At the equator a degree in either direction is about 111 km.
    track[:, 1:3] += (offset+dt[:, None]*rng.normal(0, 2, 2))/111300
    track[:, 3] += rng.uniform(-180, 180)
    track[:, 0] += rng.uniform(-6., 6.)


def _weather_profile(c, wind, error_seed=None):
    """Constant synthetic weather, independent of the recorder and flight paths."""
    east, north = wind[:2]
    if error_seed is not None:
        rng = np.random.default_rng(error_seed)
        c += rng.uniform(-1., 1.)
        east, north = wind[:2] + rng.uniform(-1.5, 1.5, 2)
    hours = {"time": ["2024-04-07T16:00", "2024-04-07T17:00"]}
    units = {"time": "iso8601"}
    for name in hourly_variables():
        if name.startswith("geopotential"):
            value, unit = (1001-int(name.split("_")[-1][:-3]))*16, "m"
        elif name.startswith("temperature"):
            value, unit = c**2/(1.4*287.05)-273.15, "°C"
        elif name.startswith("wind_speed"):
            value, unit = np.hypot(east, north), "m/s"
        else:
            value, unit = np.degrees(np.arctan2(-east, -north)) % 360, "°"
        hours[name], units[name] = [value, value], unit
    return {"latitude": 0., "longitude": 0., "elevation": 0., "utc_offset_seconds": 0,
            "hourly": hours, "hourly_units": units}


def _path(seconds, mid, base, velocity, acceleration, omega):
    """Horizontal turn with independent climb, or the ordinary quadratic path."""
    if omega == 0.:
        return _route(seconds, mid, base, velocity, acceleration)
    u = (seconds - mid)[:, None]
    lateral = np.array([-velocity[1], velocity[0], 0.])
    return (base + np.sin(omega*u)/omega * (velocity[0], velocity[1], 0.)
            + (1-np.cos(omega*u))/omega * lateral + u * (0., 0., velocity[2]))


def _add_reports(rows, label, stamps, points, rates, rng, late_rng):
    """Simulate a receiver that reports position and velocity at different resolutions."""
    # Perturb only the reported coordinates and times. All synthesized sound
    # still comes from the unperturbed path and its continuous emission clock.
    jitter = rng.normal(size=points.shape) * [3., 3., 1.]
    coordinates = _geographic(points + jitter)
    coordinates[:, :2] = np.round(coordinates[:, :2], 5)
    coordinates[:, 2] = 7.62 * np.round(coordinates[:, 2]/7.62)
    stamps = stamps + np.clip(rng.normal(0., .05, len(stamps)), -.15, .15)
    if late_rng is not None:
        # Some positions are logged after the fact. Keep the audio and
        # every other measurement identical to the on-time experiment.
        late = late_rng.random(len(stamps)) < .12
        stamps += late * late_rng.uniform(.4, .95, len(stamps))
    velocities = rates + rng.normal(size=rates.shape) * [.3, .3, .45]
    east, north, vertical = velocities.T
    speed = np.round(np.hypot(east, north)*3600/1852)
    course = np.round(np.degrees(np.arctan2(east, north)), 1) % 360
    climb = 64 * np.round(vertical * 60/(64*.3048))
    motion = np.column_stack((speed, course, climb))
    absent = rng.random(len(stamps)) < .1
    for t, pos, v, missing in zip(stamps, coordinates, motion, absent, strict=True):
        obs = (None, None, None) if missing else v
        rows.append((label, EPOCH+t, *pos, *obs))


def render(seed, scenario, *, weather_path=None, perturb=False, gap_s=None, reports=False):
    turning = scenario in ("turn", "turnwind", "turnlate", "power_turn", "cruise_turn")
    base_kind = {"turn": "tone", "turnwind": "wind", "late": "tone", "turnlate": "tone"}
    changes = None
    if scenario in ENGINE_PASSES + ENGINE_CONTROLS:
        kind = "tone"
        slopes, gap, changes = _engine_change(seed, scenario)
    else:
        kind, slopes, gap = _source(seed, base_kind.get(scenario, scenario))
    substitute = kind == "substitute" or scenario.endswith("_substitute")
    extra = np.random.default_rng([seed, 73745])
    late_rng = None
    if scenario in ("late", "turnlate"):
        if not reports:
            raise ValueError("Late positions require motion reports")
        late_rng = np.random.default_rng([seed, 461372])
    if gap_s is not None:
        gap = gap_s
    variable = scenario in VARIABLE_PASSES+VARIABLE_CONTROLS
    count = 10 if variable else 6
    rng = np.random.default_rng(seed)
    observer = np.r_[rng.uniform(-700, 700, 2), 0.]
    clock = rng.uniform(-12, 12)
    t = np.arange(RATE*SECONDS)/RATE
    audio = rng.normal(0, .055, len(t))
    audio += lfilter([.016], [1, -.924], rng.normal(size=len(t)))
    audio += .05*np.sin(2*np.pi*60*t)+.016*np.cos(2*np.pi*120*t)
    audio[94*RATE:103*RATE] *= 1.8
    angle = rng.uniform(-np.pi, np.pi)
    weather = kind in ("wind", "traffic")
    c = rng.uniform(337., 349.) if weather else 343.
    wind = np.r_[rng.uniform(-6, 6, 2), 0.] if weather else np.zeros(3)
    if weather_path is not None:
        profile = _weather_profile(c, wind, seed+550055 if perturb else None)
        weather_path.write_text(json.dumps(profile), encoding="utf-8")
    # Independent permutation. Aircraft order conveys no information.
    codes = np.random.default_rng(seed+1000).permutation(2*count+2)
    labels = iter(codes)
    expected, tracks = [], []
    for i, center in enumerate((52., 180.)):
        angle += i*rng.uniform(.7, 2.4)
        hz = rng.uniform(88, 142)
        for j in range(count):
            theta = angle if j == 0 else rng.uniform(-np.pi, np.pi)
            along = np.r_[np.cos(theta), np.sin(theta), 0.]
            normal = np.r_[-along[1], along[0], 0.]
            speed = rng.uniform(62, 117)
            climb = rng.uniform(-2, 2)
            acceleration = rng.uniform(-.1, .1)*along+rng.uniform(-.25, .25)*normal
            mid = center+(rng.uniform(-30, 30) if j else 0)
            base = observer+rng.uniform(-1400, 1400)*normal+[0., 0., rng.uniform(850., 2450.)]
            velocity = speed*along+[0, 0, climb]

            label = f"F{next(labels):02d}"
            omega = 0.
            if turning and (j or i == seed % 2):
                omega = extra.choice((-1., 1.)) * extra.uniform(.008, .023)
            if not j:
                expected.append(label)
                if kind not in ("empty", "motor") and not (i == 1 and kind == "single"):
                    active = abs(t-center) <= 61
                    heard = t[active]+clock+i*gap
                    emission = np.arange(mid-150, mid+120, .01)
                    delta = _path(emission, mid, base, velocity, acceleration, omega)-observer
                    b = delta @ wind
                    den = c*c-wind @ wind
                    delay = (b+np.sqrt(b*b+den*np.sum(delta*delta, axis=1)))/den
                    u = np.interp(heard, emission+delay, emission)-mid
                    harmonics = kind in ("overtone", "traffic") or (
                        i == 1 and (kind == "wind" or (variable and seed % 2 == 1)))
                    modulation = .65*np.sin(u/8.+seed) if scenario == "accelerate" else 0.
                    if changes is not None:
                        # Integrating a sigmoid in emission time keeps phase continuous.
                        center_s, seconds, change = changes[i]
                        modulation = change*seconds*np.logaddexp(0., (u-center_s)/seconds)
                    audio[active] += _pass_audio(kind, hz, u, slopes[i], harmonics, modulation)
            stamps = center+np.arange(-72., 73., rng.integers(3, 10))
            points = _path(stamps, mid, base, velocity, acceleration, omega)
            if kind == "missing" and not j and i == 1:
                continue
            rates = None
            if reports:
                plus = _path(stamps+.01, mid, base, velocity, acceleration, omega)
                minus = _path(stamps-.01, mid, base, velocity, acceleration, omega)
                rates = (plus-minus)/.02
                if substitute and i == 1 and not j:
                    pos = np.column_stack((stamps, np.zeros((len(stamps), 3))))
                    _substitute(seed, pos)
                    offset = pos[:, [2, 1, 3]] * [111300., 111300., 1.]
                    points = points+offset
                    rates += (offset[-1]-offset[0])/(stamps[-1]-stamps[0])
                    stamps = pos[:, 0]
                    # Keep every unrelated flight identical in the paired engine controls.
                    alternate = next(labels) if kind == "substitute" else codes[-1]
                    label = f"F{alternate:02d}"
            tracks.append((label, stamps, points, rates))
            if kind == "ambiguous" and not j:
                tracks.append((f"F{next(labels):02d}", stamps, points+[650, 420, 0], rates))
    if kind in ("motor", "street", "traffic"):
        _road_noise(audio, t, rng, kind == "traffic")
    rows = []
    for label, times, points, rates in tracks:
        if reports:
            _add_reports(rows, label, times, points, rates, extra, late_rng)
            continue
        xyz = _geographic(points)
        if kind not in ("tone", "overtone", "ambiguous"):
            xyz[:, :2] = np.round(xyz[:, :2], 6)
            xyz[:, 2] = 7.62*np.rint(xyz[:, 2]/7.62)
        if substitute and label == expected[1]:
            alternate = np.column_stack((EPOCH+times, xyz))
            _substitute(seed, alternate)
            label = f"F{next(labels):02d}"
            rows.extend((label, *row) for row in alternate)
        else:
            rows.extend((label, EPOCH+s, *pos) for s, pos in zip(times, xyz, strict=True))
    rng.shuffle(rows)
    samples = np.rint(np.clip(audio, -1., 1.)*32767).astype(np.int16)
    return samples, rows, (observer, clock, expected)


def trial(key, *, weather=None, gap_s=None, reports=False):
    seed, kind = key
    with TemporaryDirectory() as folder:
        root = Path(folder)
        profile = root/"weather.json" if weather else None
        samples, rows, truth = render(seed, kind, weather_path=profile,
                                      perturb=weather == "perturbed", gap_s=gap_s, reports=reports)
        wav, flights = root/"audio.wav", root/"tracks.csv"
        wavfile.write(wav, RATE, samples)
        with flights.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            header = ("flight_id", "time_s", "latitude", "longitude", "altitude_ellipsoid_m")
            if reports:
                header += ("ground_speed_kt", "track_deg", "vertical_rate_fpm")
            writer.writerow(header)
            writer.writerows(rows)
        result = locate_recording(wav, flights, START, (0., 0., 0.), root/"out",
                                  time_radius_s=20, area_width_km=3, weather=profile)
    observer, clock, expected = truth
    positive = kind in POSITIVE_CASES and not gap_s
    released = result["status"] == "supported_under_model"
    row = dict(seed=seed, kind=kind, ridges=result["ridges_detected"], status=result["status"],
               released=released, right_pair=None, distance_m=None, clock_error_s=None,
               within_150m_with_pair=False, within_1km=False, false_release=not positive and released)
    if released:
        distance = float(np.linalg.norm(result["estimated_enu_m"]-observer))
        error = datetime.fromisoformat(result["estimated_audio_start_utc"]).timestamp()-EPOCH-clock
        correct = result["estimated_pair"] == expected
        row.update(distance_m=distance, clock_error_s=error, right_pair=correct,
                   within_150m_with_pair=positive and correct and distance <= 150,
                   within_1km=positive and distance <= 1000)
    return row


def timing_trial(key, *, reports=False):
    """Keep everything but the second flyover's audio timing fixed per seed."""
    seed, magnitude = key
    gap_s = magnitude * int(np.random.default_rng(410591+seed).choice([-1, 1]))
    return dict(gap_s=gap_s, **trial((seed, "tone"), gap_s=gap_s, reports=reports))


def wide_trial(scene):
    """Exercise the geographic recording pipeline with the fixed long recordings."""
    from aircraft_doppler.wide_fixture import make_scene

    with TemporaryDirectory() as folder:
        root = Path(folder)
        inputs = root/"case"
        make_scene(inputs, scene)
        data = read_exact_csv(inputs/"tracks.csv")
        xyz = data[["x_m", "y_m", "z_m"]].to_numpy()
        data = data.drop(columns=["x_m", "y_m", "z_m"])
        data.time_s += EPOCH
        data[["latitude", "longitude", "altitude_ellipsoid_m"]] = _geographic(xyz)
        flights = root/"flights.csv"
        data.to_csv(flights, index=False)
        result = locate_recording(inputs/"synthetic.wav", flights, START, (0., 0., 0.), root/"out")
        truth = json.loads((inputs/"truth.json").read_text(encoding="utf-8"))
    positive = truth["expected_outcome"] == "point"
    released = result["status"] == "supported_under_model"
    row = dict(scene=scene.slug, status=result["status"], ridges=result["ridges_detected"],
               distance_m=None, right_pair=None, passed=not positive and result["status"] == "abstained")
    if released and positive:
        correct = "|".join(result["estimated_pair"]) == truth["correct_flight_pair"]
        reference = truth["stationary_virtual_receiver_xyz_m"]
        distance = float(np.linalg.norm(np.subtract(result["estimated_enu_m"], reference)))
        row.update(distance_m=distance, right_pair=correct, passed=distance <= 150 and correct)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New CSV file for all outcomes")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 17), metavar="1..16")
    parser.add_argument("--seeds", nargs=2, metavar=("START", "STOP"), type=int,
                       help="Range of random seeds, excluding STOP (default 200 220)")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--wide", action="store_true", help="Use the seven fixed 27-minute cases")
    suite.add_argument("--variable", action="store_true", help="Extra traffic, engine changes and irregular cuts")
    suite.add_argument("--timing", action="store_true",
                       help="Replay each recording with 0, 5, 10, 20 and 40 s of second-pass timing error")
    suite.add_argument("--engine", action="store_true",
                       help="Independent engine trends, power changes, five-second edits and similar flights")
    suite.add_argument("--substitute", action="store_true",
                        help="Test a missing flight replaced by a similar trajectory, using --seeds")
    parser.add_argument("--reports", action="store_true",
                        help="Add motion data and measurement noise. By itself, also test turns and delayed reports")
    suite.add_argument("--weather", choices=("exact", "perturbed"),
                       help="Supply the simulated wind and temperature, optionally with errors")
    args = parser.parse_args()
    if args.reports and args.wide:
        parser.error("The fixed long recordings have no velocity reports")
    if args.seeds and args.wide:
        parser.error("The long recordings use fixed scenes")
    seeds = range(*args.seeds) if args.seeds else SEEDS
    if seeds.start < 0 or seeds.start >= seeds.stop:
        parser.error("Choose nonnegative seeds with START < STOP")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.wide:
        from aircraft_doppler.wide_fixture import SCENES
        keys = [scene for scene in SCENES if scene.split != "pilot"]
        run = wide_trial
    elif args.timing:
        keys = [(seed, gap) for gap in (0, 5, 10, 20, 40) for seed in seeds]
        run = partial(timing_trial, reports=args.reports)
    else:
        if args.variable:
            kinds = VARIABLE_PASSES + VARIABLE_CONTROLS
        elif args.engine:
            kinds = ENGINE_PASSES + ENGINE_CONTROLS
        elif args.substitute:
            kinds = ("substitute",)
        elif args.weather:
            kinds = ("wind", "traffic", "missing", "clock", "ambiguous")
        elif args.reports:
            kinds = REPORT_PASSES + REPORT_CONTROLS
        else:
            kinds = PASSES + CONTROLS
        keys = [(seed, kind) for kind in kinds for seed in seeds]
        run = partial(trial, weather=args.weather, reports=args.reports)
    with args.output.open("x", newline="", encoding="utf-8") as out, ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(run, keys):
            if not rows:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            rows.append(row)
            writer.writerow(row)
            if args.wide:
                out.flush()
                print(row["scene"], row["status"], "pass" if row["passed"] else "fail", flush=True)
            elif len(rows) % len(seeds) == 0:
                batch = rows[-len(seeds):]
                out.flush()
                positive = row["kind"] in POSITIVE_CASES and not row.get("gap_s")
                metric = "within_150m_with_pair" if positive else "false_release"
                label = f'{abs(row["gap_s"])}s offset' if args.timing else row["kind"]
                print(label, len(batch), "trials,", sum(r["released"] for r in batch),
                      "estimates,", sum(r[metric] for r in batch), metric, flush=True)
        if args.wide and not all(r["passed"] for r in rows):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
