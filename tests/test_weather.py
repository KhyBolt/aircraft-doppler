"""Propagation and offline replay of the optional meteorological profile."""
import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np
from numpy.testing import assert_allclose
from scipy.io import wavfile

from aircraft_doppler.intake import _lat_lon, _local_frame, locate_recording
from aircraft_doppler.physics import Track, forward_curve
from aircraft_doppler.weather import Atmosphere, fetch_weather, hourly_variables
from aircraft_doppler.matching import Profile
from aircraft_doppler.search import Event
from test_field_audio import EPOCH, RATE, START, recording


def example():
    """Two hourly columns, a level underground, a crosswind and a cold layer."""
    hours = {"time": ["2024-04-07T16:00", "2024-04-07T17:00"]}
    units = {"time": "iso8601"}
    for name in hourly_variables():
        if name.startswith("geopotential"):
            h = (1000 - int(name.split("_")[-1][:-3])) * 15
            values, unit = [h, h+5], "m"
        elif name.startswith("temperature"):
            values, unit = [18, 12] if name.endswith("_2m") else [8, 2], "°C"
        elif name.startswith("wind_speed"):
            values, unit = [6, 10], "m/s"
        else:
            values, unit = [270, 270], "°"
        hours[name], units[name] = values, unit
    return {"latitude": 40., "longitude": -84., "utc_offset_seconds": 0, "elevation": 100.,
            "hourly": hours, "hourly_units": units}


class WeatherTests(unittest.TestCase):
    def test_weather_errors_affect_only_the_supplied_profile(self):
        from benchmarks.field_trials import EPOCH as epoch, render

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"weather.json"

            def sample(perturb):
                wave, rows, _ = render(2000, "wind", weather_path=path, perturb=perturb)
                model = Atmosphere.from_hourly(json.loads(path.read_text()), (0., 0., 0.),
                                               epoch, epoch-200, epoch+300)
                c, wind = model.path_mean(np.array([50., 180.]), np.array([400., 1500.]))
                return wave, rows, c, wind

            original, tracks, c, wind = sample(False)
            replay, same_tracks, other_c, other_wind = sample(True)
        np.testing.assert_array_equal(original, replay)
        np.testing.assert_array_equal(tracks, same_tracks)
        self.assertTrue(np.all((abs(c-other_c) > 0) & (abs(c-other_c) <= 1)))
        change = abs(wind[:, :2]-other_wind[:, :2])
        self.assertTrue(np.all((change > 0) & (change <= 1.5)))
        assert_allclose(wind[0], wind[1])

    def test_downloaded_tracks_and_weather_replay_the_same_solution_offline(self):
        audio, truth, flights = recording()
        origin, axes = _local_frame((0., 0., 0.))
        rows = []
        for i, (times, path) in enumerate(flights):
            xyz = origin + path @ axes
            for t, (lat, lon), height in zip(times, _lat_lon(xyz), np.linalg.norm(xyz, axis=1)-6378137.):
                rows.append([f"ab00{i}c", int((EPOCH+t)*1000), lat, lon, height/.3048,
                             0, 0, "", "adsb_icao", None, None, None])
        response = json.dumps({"rows": len(rows), "data": rows}).encode()
        profile = example()
        profile.update(latitude=0., longitude=0., elevation=0.)
        for key in profile["hourly"]:
            if key.startswith("wind_speed"):
                profile["hourly"][key] = [0., 0.]
            elif key.startswith("temperature"):
                profile["hourly"][key] = [343.**2/(1.4*287.05)-273.15]*2
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root/"recording.wav"
            wavfile.write(wav, RATE, np.rint(audio*32767).astype(np.int16))
            def run(name, tracks=None, **opts):
                return locate_recording(wav, tracks, START, (0., 0., 0.), root/name,
                                        area_width_km=2, time_radius_s=15, **opts)

            with patch("aircraft_doppler.archive.urlopen", return_value=BytesIO(response)) as archive, \
                    patch("aircraft_doppler.weather.urlopen",
                          return_value=BytesIO(json.dumps(profile).encode())) as weather:
                live = run("automatic", save_tracks=True, weather="auto")
                self.assertEqual(live["status"], "supported_under_model", live["abstention_reasons"])
                self.assertLess(np.linalg.norm(live["estimated_enu_m"]-truth), 50)
                tracks = root/"automatic"/"tracks.csv"
                self.assertNotIn("ab000c", tracks.read_text())
                saved = run("offline", tracks, weather=root/"automatic"/"weather.json")
                self.assertEqual(live["estimated_pair"], saved["estimated_pair"])
                self.assertEqual(live["estimated_audio_start_utc"], saved["estimated_audio_start_utc"])
                self.assertEqual(live["estimated_lat_lon"], saved["estimated_lat_lon"])
                self.assertEqual(live["verification"], saved["verification"])
                archive.assert_called_once()
                weather.assert_called_once()
            with patch("aircraft_doppler.weather.urlopen", side_effect=TimeoutError):
                failed = run("failed", tracks, weather="auto")
            self.assertEqual(failed["status"], "weather_unavailable")
            self.assertNotIn("estimated_lat_lon", failed)
            self.assertFalse((root/"failed"/"weather.json").exists())

    def test_expired_budget_never_starts_a_weather_request(self):
        with patch("aircraft_doppler.weather.urlopen") as request:
            with self.assertRaisesRegex(ValueError, "No time left"):
                fetch_weather("auto", (40., -84., 0.), 0., 0., 100., None, deadline=-1)
            request.assert_not_called()

    def test_interrupted_download_retries_once_with_remaining_time(self):
        t = 1712505600
        payload = json.dumps(example()).encode()
        with (tempfile.TemporaryDirectory() as folder,
              patch("aircraft_doppler.weather.perf_counter", side_effect=[10, 28]),
              patch("aircraft_doppler.weather.urlopen",
                    side_effect=[URLError(TimeoutError()), BytesIO(payload)]) as request):
            dest = Path(folder)/"weather.json"
            fetch_weather("auto", (40., -84., 115.), t, t, t+3590, dest, deadline=35)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertEqual([c.kwargs["timeout"] for c in request.call_args_list], [20, 7])

    def test_no_retries_for_http_errors_or_past_deadline(self):
        for error, ticks, calls in ((HTTPError("url", 429, "slow down", {}, None), [0], 1),
                                    (TimeoutError(), [2, 10], 1),
                                    (ConnectionResetError(), [1, 2], 2)):
            with (self.subTest(error=type(error)),
                  patch("aircraft_doppler.weather.perf_counter", side_effect=ticks),
                  patch("aircraft_doppler.weather.urlopen", side_effect=error) as request):
                with self.assertRaisesRegex(ValueError, "No time left|weather unavailable"):
                    fetch_weather("auto", (40., -84., 0.), 0., 0., 100., None, deadline=10)
                self.assertEqual(request.call_count, calls)

    def test_an_incompatible_bystander_does_not_discard_valid_tracks(self):
        times = np.arange(80.)
        event = Event((10., 50.), 30., (80., 120., .5),
                      trace_points=[(s, 120.-s*.25) for s in times[10:51]])
        flights = [Track(str(v), times, np.column_stack(((times-25)*v, 0*times, 1200.+0*times)))
                   for v in (71., 315., 370.)]
        weather = Atmosphere(np.array([0., 100.]), np.array([0., 2500.]),
                             np.broadcast_to([325., -16., 0.], (2, 2, 3)))
        profile = Profile(flights, [event], field=True, atmosphere=weather)
        self.assertEqual(profile.audit["excluded_segments"], 2)
        self.assertEqual(set(profile.table([(0, 0, 0)]).flight_pair), {"71.0"})
        with self.assertRaises(ValueError):
            forward_curve(flights[1], (0., 0., 0.), atmosphere=weather)

    def test_load_once_and_replay_without_network_or_recorder_coordinates(self):
        t = 1712505600  # 2024-04-07 16:00 UTC
        center = (40.0031, -84.0017, 115.)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/"weather.json"
            with patch("aircraft_doppler.weather.urlopen") as request:
                request.return_value.__enter__.return_value.read.return_value = json.dumps(example()).encode()
                air = fetch_weather("auto", center, t, t, t+3590, dest)
                url = request.call_args.args[0]
                self.assertNotIn("40.0031", url)
                self.assertNotIn("-84.0017", url)
                self.assertIn("start_date=2024-04-07", url)
                self.assertIn("gfs_global", url)
                replay = fetch_weather(dest, center, t, t, t+3590, Path(folder)/"replayed.json")
                request.assert_called_once()
            times = np.array([0., 900., 1800., 2700., 3590.])
            h = np.array([0., 125., 600., 700., 7500.])
            c, wind = air.path_mean(times, h)
            assert_allclose(wind[:, 0], 6+4*times/3600, atol=1.e-6)
            assert_allclose(wind[:, 1:], 0., atol=1.e-6)
            self.assertTrue(340. < c[0] < 343.)
            self.assertLess(c[-1], c[0]-5.)
            for a, b in zip((c, wind), replay.path_mean(times, h), strict=True):
                assert_allclose(a, b, atol=0)

    def test_invalid_profiles_do_not_silently_revert_to_still_air(self):
        t = 1712505600
        for change in (lambda r: r.update(latitude=15.),
                       lambda r: r.update(utc_offset_seconds=3600),
                       lambda r: r["hourly_units"].update(wind_speed_10m="km/h"),
                       lambda r: r["hourly"].update(time=["2024-04-07T16:00"]*2),
                       lambda r: r["hourly"].update(temperature_2m=[None, 23.]),
                       lambda r: r["hourly"].update(geopotential_height_850hPa=[6000., 570.])):
            data = example()
            change(data)
            with self.assertRaises(ValueError):
                Atmosphere.from_hourly(data, (40., -84., 115.), t, t, t+1000)
        with self.assertRaises(ValueError):
            Atmosphere.from_hourly(example(), (40., -84., 115.), t, t, t+8000)

    def test_advected_wavefront_and_frequency_are_consistent(self):
        tr = np.arange(-10., 11.)
        trajectory = Track("a", tr, np.column_stack((5000.+70.*tr, tr*0., tr*0.)))
        times = np.array([-3600., 3600.])
        for u in (-12., 0., 15.):
            col = np.broadcast_to([343., u, 0.], (2, 2, 3))
            air = Atmosphere(times, np.array([0., 12000.]), col)
            curve = forward_curve(trajectory, (0., 0., 0.), atmosphere=air)
            # The source is east of us. Westerly wind slows sound travelling west.
            dt = (5000.+70.*curve.emission_s)/(343.-u)
            assert_allclose(curve.arrival_s-curve.emission_s, dt, atol=1.e-8)
            assert_allclose(curve.ratio, 1/(1+70./(343.-u)), atol=1.e-8)
        col = np.broadcast_to([343., 0., 0.], (2, 2, 3))
        air = Atmosphere(times, np.array([0., 12000.]), col)
        legacy = forward_curve(trajectory, (5000., 1400., 0.))
        test = forward_curve(trajectory, (5000., 1400., 0.), atmosphere=air)
        assert_allclose(test.arrival_s, legacy.arrival_s, atol=1.e-8)
        assert_allclose(test.ratio, legacy.ratio, atol=3.e-5)
