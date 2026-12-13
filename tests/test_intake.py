import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from aircraft_doppler import __version__
from aircraft_doppler.archive import ArchiveError, ArchiveTimeout
from aircraft_doppler.audio import _decode_media, audio_channels, read_audio
from aircraft_doppler.benchmark import _write_json
from aircraft_doppler.cli import main
from aircraft_doppler.intake import _guidance, _lat_lon, _local_frame, _utc
from aircraft_doppler.io import load_tracks
from aircraft_doppler.physics import Track, forward_curve, geodetic_to_ecef
from aircraft_doppler.search import Event
from aircraft_doppler.wide import BudgetExceeded
from test_result_map import map_data


def tone(frequency):
    return np.rint(12000 * np.sin(2 * np.pi * frequency * np.arange(24000) / 8000)).astype(np.int16)


def peak(signal, rate):
    frequencies = np.fft.rfftfreq(len(signal), 1 / rate)
    return frequencies[np.argmax(abs(np.fft.rfft(signal)))]


def invoke(*args, terminal=False):
    stdout = io.StringIO()
    stdout.isatty = lambda: terminal
    stderr = io.StringIO()
    stderr.isatty = lambda: terminal
    with patch("sys.argv", ["aircraft-doppler", *map(str, args)]):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                status = main()
            except SystemExit as error:
                status = error.code
    return status, stdout.getvalue(), stderr.getvalue()


class LocationSummaryTests(unittest.TestCase):
    def test_clock_boundary_is_distinct_from_a_timeout(self):
        result = {"status": "abstained", "ridges_detected": 2, "clock_half_width_s": 80,
                  "abstention_reasons": ["Best clock offset reaches the global uncertainty bound"]}
        self.assertIn("--time-radius-s 120", _guidance(result, 120))
        result["clock_half_width_s"] = 120
        self.assertIn("time zone", _guidance(result, 120))
        self.assertNotIn("--time-radius-s", _guidance(result, 120))
        result["status"] = "timed_out"
        self.assertIn("--max-seconds", _guidance(result, 120))

    def test_installed_version(self):
        self.assertEqual(invoke("--version"), (0, f"aircraft-doppler {__version__}\n", ""))

    def test_terminal_hides_unverified_coordinates_and_redirects_preserve_json(self):
        report = {"status": "abstained", "diagnostic_candidate": {"lat_lon": [1.23456, 2.34567]},
                  "ridges_detected": 1, "track_segments": 32,
                  "abstention_reasons": ["Only one pass held up."], "flight_data": {}, "atmosphere": {}}
        with patch("aircraft_doppler.intake.locate_recording", return_value=report):
            args = ["locate", "--audio", "a.wav", "--start-utc", "2024-04-07T16:34:18Z",
                    "--area-center", "0", "0", "0", "--output", "test"]
            code, message, _ = invoke(*args, terminal=True)
            self.assertEqual(code, 2)
            self.assertIn("No verified location", message)
            self.assertIn("Only one pass", message)
            self.assertNotIn("1.23456", message)
            self.assertIn("result-map.html", message)
            self.assertEqual(json.loads(invoke(*args, "--json", terminal=True)[1]), report)
            self.assertEqual(json.loads(invoke(*args)[1]), report)
            report.update(status="supported_under_model", estimated_lat_lon=[-1.234566, 2.345674],
                          atmosphere={"saved_json": "weather.json"}, flight_data={"saved_csv": "tracks.csv"},
                          estimated_audio_start_utc="2024-04-07T16:34:19+00:00", abstention_reasons=[])
            code, message, _ = invoke(*args, terminal=True)
            self.assertEqual(code, 0)
            self.assertIn("-1.23457, 2.34567", message)
            self.assertIn("16:34:19", message)
            self.assertIn("weather.json", message)
            self.assertIn("tracks.csv", message)


class AudioIntakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mono = self.root / "tone with space.wav"
        self.stereo = self.root / "stereo.wav"
        wavfile.write(self.mono, 8000, tone(120))
        wavfile.write(self.stereo, 8000, np.column_stack((tone(200), tone(260))))

    def ffmpeg(self, *args):
        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg is not installed")
        result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *map(str, args)],
                                capture_output=True, text=True)
        if result.returncode and "Unknown encoder" in result.stderr:
            self.skipTest(result.stderr.strip())
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pcm_channel_selection_without_ffmpeg(self):
        with patch("aircraft_doppler.audio.subprocess.run") as decoder:
            rate, signal = read_audio(self.stereo, channel=1)
            decoder.assert_not_called()
        self.assertEqual(rate, 2000)
        self.assertAlmostEqual(peak(signal, rate), 260, delta=1)

    def test_long_stereo_resampling_preserves_phase_at_block_boundaries(self):
        from scipy.signal import resample_poly
        # Non-integer rate conversion and an incomplete final block.
        rng = np.random.default_rng(92)
        samples = rng.integers(-20000, 20000, (2_102_643, 2), dtype=np.int16)
        wavfile.write(self.stereo, 44100, samples)
        rate, signal, duration = read_audio(self.stereo, channel=1, include_duration=True)
        self.assertEqual((rate, duration), (2000, len(samples)/44100))
        np.testing.assert_allclose(signal, resample_poly(samples[:, 1]/32768., 20, 441),
                                   atol=1e-12, rtol=1e-12)

    def test_media_wheel_can_supply_decoder_without_a_system_ffmpeg(self):
        from types import SimpleNamespace
        from aircraft_doppler.audio import _ffmpeg
        helper = SimpleNamespace(get_ffmpeg_exe=lambda: "packaged-ffmpeg")
        with patch("shutil.which", return_value=None), patch.dict("sys.modules", {"imageio_ffmpeg": helper}):
            self.assertEqual(_ffmpeg(), "packaged-ffmpeg")
        with patch("shutil.which", return_value="system-ffmpeg"):
            self.assertEqual(_ffmpeg(), "system-ffmpeg")

    def test_mp3_channel_and_compressed_wav(self):
        mp3 = self.root / "stereo.mp3"
        compressed = self.root / "compressed.wav"
        self.ffmpeg("-i", self.stereo, "-c:a", "libmp3lame", "-b:a", "48k", mp3)
        self.ffmpeg("-i", self.mono, "-c:a", "adpcm_ima_wav", compressed)
        for path, channel, expected in ((mp3, 1, 260), (compressed, 0, 120)):
            with self.subTest(path=path.name):
                rate, signal = read_audio(path, channel=channel)
                self.assertAlmostEqual(peak(signal, rate), expected, delta=1)
                self.assertAlmostEqual(len(signal) / rate, 3, delta=.15)

    def test_both_channels_use_one_decode_and_one_native_duration(self):
        mp3 = self.root / "both.mp3"
        self.ffmpeg("-i", self.stereo, "-c:a", "libmp3lame", "-b:a", "48k", mp3)
        with patch("aircraft_doppler.audio._decode_media", wraps=_decode_media) as decoder:
            with audio_channels(mp3) as (duration, channels):
                peaks = {i: round(peak(signal, 2000)) for i, signal in channels}
            decoder.assert_called_once()
            self.assertFalse(decoder.call_args.args[1].exists())
        self.assertEqual(peaks, {0: 200, 1: 260})
        self.assertAlmostEqual(duration, 3., delta=.15)

    def test_video_maps_first_audio_stream_even_if_later_stream_has_more_channels(self):
        video = self.root / "two-tracks.mp4"
        self.ffmpeg("-f", "lavfi", "-i", "color=s=16x16:r=2:d=3", "-i", self.mono,
                    "-i", self.stereo, "-map", "0:v", "-map", "1:a", "-map", "2:a",
                    "-c:v", "mpeg4", "-c:a", "aac", video)
        rate, signal = read_audio(video)
        self.assertAlmostEqual(peak(signal, rate), 120, delta=1)
        with self.assertRaisesRegex(ValueError, "Only channel 0"):
            read_audio(video, channel=1)

    def test_no_audio_video_has_clear_cli_error(self):
        video = self.root / "silent video.mp4"
        self.ffmpeg("-f", "lavfi", "-i", "color=s=16x16:r=2:d=1", "-c:v", "mpeg4", video)
        status, _, stderr = invoke("spectrogram", video, self.root / "unused.npz")
        self.assertEqual(status, 2)
        self.assertIn("No audio stream", stderr)
        self.assertNotIn("Traceback", stderr)
        self.assertFalse((self.root / "unused.npz").exists())

    def test_empty_wav_and_missing_ffmpeg_have_clear_errors(self):
        mp3 = self.root / "media.mp3"
        mp3.touch()
        with patch("aircraft_doppler.audio.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "Install ffmpeg"):
                read_audio(mp3)
        empty = self.root / "empty.wav"
        wavfile.write(empty, 8000, np.array([], dtype=np.int16))
        with self.assertRaisesRegex(ValueError, "no samples"):
            read_audio(empty)


class RecordingIntakeTests(unittest.TestCase):
    def test_velocity_aids_quantized_positions_but_cannot_replace_geometry(self):
        from aircraft_doppler.motion import _adjust_positions

        t = np.arange(40.)*4
        speed = np.array([70., -13., 1.])
        truth = np.array([132., 450., 670.]) + t[:, None]*speed
        raw = truth.copy()
        raw[:, 2] = np.round(raw[:, 2]/7.62)*7.62
        raw[:, 0] += 3*(-1.)**np.arange(len(t))
        measured = np.tile(speed, (len(t), 1))
        adjusted, count = _adjust_positions(t, raw, measured)
        self.assertEqual(count, len(t)-1)
        self.assertLess(np.linalg.norm(adjusted-truth), .3*np.linalg.norm(raw-truth))
        np.testing.assert_allclose(adjusted.mean(axis=0), raw.mean(axis=0), atol=1e-8)
        for rejected in (None, -measured, np.full_like(raw, np.nan)):
            result, count = _adjust_positions(t, raw, rejected)
            self.assertEqual(count, 0)
            np.testing.assert_array_equal(result, raw)

    def test_utc_requires_timezone_and_normalizes_offset(self):
        with self.assertRaisesRegex(ValueError, "include a timezone"):
            _utc("2024-04-07T16:34:18")
        self.assertEqual(_utc("2024-04-07T18:34:18+02:00"),
                         _utc("2024-04-07T16:34:18Z"))

    def test_silence_with_compatible_tracks_abstains_without_point(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            wavfile.write(path / "silent.wav", 2000, np.zeros(16000, dtype=np.int16))
            tracks = path / "tracks.csv"
            tracks.write_text("flight_id,time_s,latitude,longitude,altitude_ellipsoid_m\n" +
                              "".join(f"sim-a,{1712507658+i},5,{5+.0003*i},1050\n" for i in range(7)))
            out = path / "out"
            status, stdout, stderr = invoke("locate", "--audio", path / "silent.wav",
                                           "--tracks", tracks, "--start-utc", "2024-04-07T16:34:18Z",
                                           "--area-center", "5", "5", "100", "--output", out)
            self.assertEqual((status, stderr), (2, ""))
            result = json.loads(stdout)
            self.assertEqual(result, json.loads((out / "inference.json").read_text()))
            self.assertEqual(result["status"], "abstained")
            self.assertEqual(result["outcome"], "no_supported_ridge")
            self.assertEqual((result["area_width_m"], result["clock_half_width_s"]), (10000, 80))
            self.assertEqual(result["ridges_detected"], 0)
            self.assertIn("0 passed", result["abstention_reasons"][0])
            self.assertFalse(any(key.startswith("estimated_") for key in result))
            self.assertEqual(sorted(item.name for item in out.iterdir()),
                             ["inference.json", "result-map.html"])
            data = map_data(out / "result-map.html")
            self.assertFalse(data["accepted"])
            self.assertIsNone(data["receiver"])
            self.assertIsNone(result["diagnostic_candidate"])
            self.assertIsNone(data["diagnostic_candidate"])
            self.assertIsNone(data["published_reference"])
            self.assertIsNone(data["reference_separation_m"])
            self.assertEqual((data["grid"], data["tracks"]), ([], []))
            self.assertEqual(data["reasons"], result["abstention_reasons"])
            self.assertEqual(len(data["boundary"]), 4)

    def test_diagnostic_candidate_is_retained_without_promoting_a_fix(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            tracks = path / "tracks.csv"
            tracks.write_text("flight_id,time_s,latitude,longitude,altitude_ellipsoid_m\n" +
                              "".join(f"sim-a,{1712507658+i},5,{5+.0003*i},1050\n" for i in range(7)))
            for mode, public_status, candidate_status, outcome in (
                ("abstained", "abstained", "not_accepted", "candidate_found"),
                ("timed_out", "timed_out", "partial_fit_not_accepted", "time_budget_reached"),
                ("supported_in_this_fixture", "supported_under_model", "also_supported", "estimate_supported"),
            ):
                with self.subTest(mode=mode):
                    out = path / mode
                    def recorded_fit(_audio, _tracks, _points, guarded, **kwargs):
                        guarded.mkdir()
                        (guarded / "grid_25m.csv").write_text(
                            "x_m,y_m,z_m,loss_hz2\n25,0,0,0.125\n")
                        fit = {"status": mode, "abstention_reasons": ["gate"] if mode != "supported_in_this_fixture" else [],
                               "best_fit_diagnostic":{"xyz_m": [25,0,0], "loss_hz2": .125}}
                        if mode == "timed_out":
                            (guarded / "inference.json").write_text(json.dumps(fit))
                            raise BudgetExceeded("budget")
                        if mode == "supported_in_this_fixture":
                            fit.update(estimated_xyz_m=[25,0,0], estimated_pair="sim-a|sim-b",
                                       estimated_clock_offset_s=0, evidence_grade="conditional_on_supplied_track_catalogue")
                        return fit
                    with patch("aircraft_doppler.intake.infer", side_effect=recorded_fit):
                        exit_code, stdout, stderr = invoke(
                            "locate", "--audio", path/"unused.wav", "--tracks", tracks,
                            "--start-utc", "2024-04-07T16:34:18Z",
                            "--area-center", "5", "5", "100", "--output", out,
                            "--published-reference", "5", "5")
                    self.assertEqual(stderr, "")
                    result = json.loads(stdout)
                    data = map_data(out/"result-map.html")
                    self.assertEqual(result["status"], public_status)
                    self.assertEqual(result["outcome"], outcome)
                    if public_status == "timed_out":
                        self.assertIn("--max-seconds", result["guidance"])
                        self.assertEqual(data["guidance"], result["guidance"])
                    self.assertEqual(exit_code, 0 if public_status == "supported_under_model" else 2)
                    candidate = result["diagnostic_candidate"]
                    self.assertEqual(candidate["status"], candidate_status)
                    self.assertEqual(candidate["enu_m"], [25,0,0])
                    self.assertAlmostEqual(candidate["lat_lon"][0], 5, places=7)
                    self.assertGreater(candidate["lat_lon"][1], 5)
                    self.assertEqual(data["diagnostic_candidate"]["lat_lon"], candidate["lat_lon"])
                    self.assertEqual(data["grid"][0]["spacing_m"], 25)
                    self.assertEqual(data["grid"][0]["centers_en_m"], [[25,0]])
                    self.assertEqual(data["published_reference"]["lat_lon"], [5,5])
                    self.assertAlmostEqual(data["reference_separation_m"], 25, delta=.2)
                    self.assertNotIn("published_reference", result)
                    if public_status == "supported_under_model":
                        self.assertEqual(result["estimated_lat_lon"], candidate["lat_lon"])
                        self.assertIsNotNone(data["receiver"])
                    else:
                        self.assertNotIn("estimated_lat_lon", result)
                        self.assertIsNone(data["receiver"])

    def test_locate_scores_one_ridge_without_releasing_a_fix(self):
        epoch = 1712507658
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            audio = path / "audio.wav"
            wavfile.write(audio, 8000, np.tile(tone(120), 20))
            tracks = path / "tracks.csv"
            times = np.arange(44.)
            tracks.write_text("flight_id,time_s,latitude,longitude,altitude_ellipsoid_m\n" +
                              "".join(f"pass,{epoch+index},0.008,{(index-21)*.00065},800\n" for index in range(44)))
            track = Track("pass", times, np.column_stack((72.36*(times-21),
                          np.full_like(times, 884.6), np.full_like(times, 800))))
            curve = forward_curve(track, (0, 0, 0))
            audio_times = np.arange(10., 36., .5)
            frequencies = 120*np.interp(audio_times, curve.arrival_s, curve.ratio)
            event = Event((10., 35.5), 24., (115, 125, .2),
                          trace_points=np.column_stack((audio_times, frequencies)).tolist())
            proposal = {"band_hz": [60, 200]}
            with patch("aircraft_doppler.wide.detect_field_events", return_value=(
                    [event], {"selected": [proposal], "supported_proposals": [proposal], "rejected": []})) as detector:
                code, stdout, stderr = invoke(
                    "locate", "--audio", audio, "--tracks", tracks, "--output", path/"out",
                    "--start-utc", "2024-04-07T16:34:18Z", "--area-center", "0", "0", "0")
            detector.assert_called_once()
            self.assertEqual((code, stderr), (2, ""))
            report = json.loads(stdout)
            self.assertEqual(report["outcome"], "candidate_found")
            self.assertEqual(report["ridges_detected"], 1)
            self.assertEqual(report["audio_audit"]["selected"], [dict(proposal, channel=0)])
            self.assertEqual(report["audio_audit"]["channels_checked"], [0])
            self.assertIn("same spot", report["guidance"])
            self.assertIsNotNone(report["diagnostic_candidate"])
            self.assertFalse(any(key.startswith("estimated_") for key in report))


class ContinuousRecordingTests(unittest.TestCase):
    def test_reconstructs_two_flyovers_and_recovers_when_a_third_lacks_tracks(self):
        """Render received phase independently; do not inject any ridge or track identities."""
        rate, epoch = 2000, 1712507658
        truth = np.array([70., -40., 0.])
        origin, axes = _local_frame((0., 0., 0.))
        time = np.arange(560 * rate) / rate
        audio = np.random.default_rng(45931).normal(0, .026, len(time))
        rows = []
        passes = (
            (56, 117, (103, 0, 0), (0, 205, 750), .082),
            (171, 112, (0, -116, 0), (150, 0, 830), .079),
            (286, 126, (0, 117, 0), (-80, 0, 710), .14),
        )
        for i, (mid, frequency, velocity, base, amplitude) in enumerate(passes):
            use = abs(time - mid - 5) < 60
            arrival = time[use] + 3  # Shared recorder clock offset.
            emission = arrival - 4
            for _ in range(8):
                delta = base + (emission - mid)[:, None] * velocity - truth
                distance = np.linalg.norm(delta, axis=1)
                emission -= (emission + distance / 343 - arrival) / (1 + (delta @ velocity) / (distance * 343))
            envelope = np.exp(-((emission - mid) / 42)**6) * np.minimum(1., 2200 / distance)
            phase = 2 * np.pi * frequency * emission
            audio[use] += amplitude * envelope * (np.sin(phase) + .15 * np.sin(2 * phase + .4))
            if i == 1:
                two_passes = audio[:225 * rate].copy()
            times = np.arange(mid - 62, mid + 63, 2)
            xyz = (base + (times - mid)[:, None] * velocity) @ axes + origin
            lat, lon = np.asarray(_lat_lon(xyz)).T
            alt = np.linalg.norm(xyz, axis=1) - 6378137.  # Spherical height approximation for this equatorial fixture.
            rows.extend(zip([f"pass-{i}"] * len(times), epoch + times, lat, lon, alt))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for case, count, samples, catalogue in (
                ("two", 2, two_passes, rows[:-63]),
                ("unmatched-third", 3, audio, rows[:-63]),
                ("all-matched", 3, audio, rows),
                ("archive", 3, audio, rows[:-63]),
            ):
                with self.subTest(case=case):
                    tracks = path / f"tracks-{case}.csv"
                    with tracks.open("w", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(("flight_id", "time_s", "latitude", "longitude", "altitude_ellipsoid_m"))
                        writer.writerows(catalogue)
                    recording = path / f"recording-{case}.wav"
                    wavfile.write(recording, rate, np.rint(samples * 32767).astype(np.int16))
                    out = path / f"result-{case}"
                    track_option = () if case == "archive" else ("--tracks", tracks)
                    retained_tracks = load_tracks(tracks)
                    with patch("aircraft_doppler.intake.fetch_regional_tracks",
                               return_value=(retained_tracks, {"provider": "adsb.lol"})) as fetch:
                        code, stdout, stderr = invoke(
                            "locate", "--audio", recording, *track_option,
                            "--start-utc", "2024-04-07T16:34:18Z", "--time-radius-s", 6,
                            "--area-center", 0, 0, 0, "--area-width-km", 1, "--output", out)
                    self.assertEqual(stderr, "")
                    report = json.loads(stdout)
                    self.assertEqual(code, 0, report["abstention_reasons"])
                    self.assertEqual(report["ridges_detected"], count)
                    if case != "all-matched":
                        self.assertEqual(report["estimated_pair"], ["pass-0", "pass-1"])
                    if case == "archive":
                        fetch.assert_called_once()
                        self.assertEqual(fetch.call_args.args, ((0., 0., 0.), 1, epoch - 186, epoch + 581))
                        self.assertEqual(report["flight_data"]["status"], "loaded")
                        self.assertIn("normalized_archive_tracks", report["input_sha256"])
                    else:
                        fetch.assert_not_called()
                    self.assertLess(np.linalg.norm(np.array(report["estimated_enu_m"]) - truth), 40)
                    self.assertEqual(len(map_data(out / "result-map.html")["tracks"]), 2)
                    if count == 3:
                        audit = report["audio_audit"]
                        selected = audit["matched_ridge_indices"]
                        self.assertEqual(report["estimated_pair"], [f"pass-{i}" for i in selected])
                        if case == "unmatched-third":
                            self.assertEqual(selected, [0, 1])
                            self.assertGreater(audit["selected"][2]["audio_quality"], audit["selected"][0]["audio_quality"])


class ArchiveIntakeTests(unittest.TestCase):
    def test_lookup_skipped_without_an_audio_ridge(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            recording = path / "silence.wav"
            wavfile.write(recording, 2000, np.zeros(16000, dtype=np.int16))
            out = path / "out"
            with (patch("aircraft_doppler.intake.fetch_regional_tracks") as fetch,
                  patch("aircraft_doppler.intake.fetch_height") as ground):
                code, stdout, stderr = invoke(
                    "locate", "--audio", recording, "--start-utc", "2024-04-07T16:34:18Z",
                    "--area-center", 0, 0, "auto", "--output", out)
            fetch.assert_not_called()
            ground.assert_not_called()
            self.assertEqual((code, stderr), (2, ""))
            report = json.loads(stdout)
            self.assertEqual(report["flight_data"]["status"], "not_requested")
            self.assertEqual(report["terrain"]["status"], "not_requested")
            self.assertIsNone(report["area_center_lat_lon_ellipsoid_m"][2])
            self.assertEqual(report["outcome"], "no_supported_ridge")
            with patch("aircraft_doppler.intake.fetch_regional_tracks") as fetch:
                args = ("locate", "--audio", recording, "--start-utc", "2024-04-07T16:34:18Z",
                        "--area-center", 0, 0, 0, "--weather", "auto")
                _, message, progress = invoke(*args, "--output", path / "terminal", terminal=True)
                self.assertIn("No verified location", message)
                self.assertIn("Listening", progress)
                self.assertNotIn("Downloading", progress)
                _, raw, progress = invoke(*args, "--output", path / "json", "--json", terminal=True)
                self.assertEqual(json.loads(raw)["outcome"], "no_supported_ridge")
                self.assertEqual(progress, "")
                fetch.assert_not_called()

    def test_missing_or_unavailable_archive_is_not_a_failed_audio_detection(self):
        epoch = 1712507658
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            first, later = path / "first.wav", path / "later.wav"
            wavfile.write(first, 8000, np.tile(tone(120), 22))
            wavfile.write(later, 8000, np.tile(tone(120), 23))
            times = np.arange(2, 63, .5)
            event = Event((2., 62.5), 32., (115, 125, .2),
                          trace_points=np.column_stack((times, 130 - .6 * times)).tolist())
            proposal = {"center_audio_s": 32.}
            detected = ([event], {"selected": [proposal], "supported_proposals": [proposal], "rejected": []})
            for message, failure in (
                ("archive_unavailable", ArchiveError("Historical source unavailable")),
                ("archive_timeout", ArchiveTimeout("Historical source timed out")),
                ("archive_no_tracks", None),
            ):
                with self.subTest(message=message), \
                        patch("aircraft_doppler.wide.detect_field_events", return_value=detected), \
                        patch("aircraft_doppler.intake.fetch_regional_tracks", side_effect=failure,
                              return_value=([], {"provider": "adsb.lol"})) as fetch:
                    out = path / message
                    code, stdout, stderr = invoke(
                        "locate", "--audio", first, "--second-audio", later, "--clip-gap-s", 90.5,
                        "--start-utc", "2024-04-07T16:34:18Z", "--time-radius-s", 7,
                        "--area-center", 0, 0, 0, "--area-width-km", 1, "--output", out)
                    self.assertEqual((code, stderr), (2, ""))
                    report = json.loads(stdout)
                    # The requested window covers the second clip after the gap.
                    self.assertEqual(fetch.call_args.args, ((0., 0., 0.), 1, epoch - 187, epoch + 181.5))
                    self.assertEqual(report["ridges_detected"], 2)
                    self.assertEqual(report["outcome"], message)
                    self.assertEqual(report["flight_data"]["status"], message)
                    if message == "archive_no_tracks":
                        self.assertIn("--tracks", report["guidance"])
                    self.assertIsNone(report["diagnostic_candidate"])
                    self.assertIsNone(map_data(out / "result-map.html")["receiver"])


class TwoClipIntakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.first = self.root / "first.wav"
        self.second = self.root / "second.wav"
        self.tracks = self.root / "tracks.csv"
        self.epoch = 1712507658

    def locate(self, output, *options):
        return invoke("locate", "--audio", self.first, "--tracks", self.tracks,
                      "--start-utc", "2024-04-07T16:34:18Z", "--area-center", "0", "0", "0",
                      "--output", self.root / output, *options)

    def test_long_gap_uses_just_the_two_clip_windows_on_different_utc_days(self):
        wavfile.write(self.first, 8000, np.tile(tone(120), 22))
        wavfile.write(self.second, 8000, np.tile(tone(120), 23))
        times = np.arange(2, 63, .5)
        event = Event((2., 62.5), 32., (90, 125, .2),
                      trace_points=np.column_stack((times, 130 - .6 * times)).tolist())
        proposal = {"center_audio_s": 32.}
        detected = ([event], {"selected": [proposal], "supported_proposals": [proposal], "rejected": []})
        gap = 20*3600 + .25
        with (patch("aircraft_doppler.wide.detect_field_events", return_value=detected),
              patch("aircraft_doppler.archive._fetch", return_value=[]) as fetch):
            code, stdout, stderr = invoke(
                "locate", "--audio", self.first, "--second-audio", self.second, "--clip-gap-s", gap,
                "--start-utc", "2024-04-07T16:34:18Z", "--time-radius-s", 80,
                "--area-center", 0, 0, 0, "--output", self.root/"gap")
        self.assertEqual((code, stderr), (2, ""))
        receipt = json.loads(stdout)["flight_data"]
        self.assertEqual(receipt["status"], "archive_no_tracks")
        self.assertEqual(fetch.call_count, 2)
        intervals = receipt["audit"]["queried_intervals_utc"]
        self.assertEqual([[(_utc(s).timestamp()-self.epoch) for s in pair] for pair in intervals],
                         [[-260, 66+340], [gap-340, gap+69+95]])

    def test_locate_rejects_invalid_clip_options_and_bounds(self):
        cases = [(("--clip-gap-s", 3), "--clip-gap-s requires --second-audio"),
                 (("--second-start-utc", "2024-04-07T16:35:18Z"), "--second-start-utc requires --second-audio"),
                 (("--second-audio", self.second, "--second-start-utc", "2024-04-07T16:35:18"),
                  "--second-start-utc must include a timezone"),
                 (("--second-audio", self.second, "--second-start-utc", "2024-04-07T16:33:18Z"),
                  "--second-start-utc must be later"),
                 (("--second-audio", self.second, "--second-start-utc", "2024-04-07T16:35:18Z", "--clip-gap-s", 60),
                  "not allowed with argument"),
                 (("--second-audio", self.second), "positive, finite --clip-gap-s")]
        cases.extend((("--second-audio", self.second, "--clip-gap-s", gap), "positive, finite --clip-gap-s")
                     for gap in (0, -1, "nan", "inf"))
        for option, above_maximum in (("--area-width-km", 31), ("--time-radius-s", 3601)):
            cases.extend(((option, value), f"{option} must be a whole number") for value in (0, above_maximum))
            cases.append(((option, "1.5"), f"{option}: invalid int value"))
        for options, message in cases:
            with self.subTest(options=options):
                code, stdout, stderr = self.locate("invalid", *options)
                self.assertEqual((code, stdout), (2, ""))
                self.assertIn(message, stderr)
                self.assertNotIn("Traceback", stderr)

    def test_locate_rejects_overlapping_clips_but_allows_adjacent_clips(self):
        sample_rate = 8000
        first_samples = np.append(tone(120), np.int16(0))
        first_duration = len(first_samples) / sample_rate
        wavfile.write(self.first, sample_rate, first_samples)
        wavfile.write(self.second, sample_rate, tone(220))
        self.tracks.write_text("flight_id,time_s,latitude,longitude,altitude_ellipsoid_m\n" +
                               "".join(f"first-pass,{self.epoch + index},0.006,{index*.00065},800\n"
                                       for index in range(4)))
        options = ("--second-audio", self.second, "--area-width-km", 1)
        code, stdout, stderr = self.locate("overlap", *options, "--clip-gap-s", 3)
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("clips must not overlap", stderr)

        code, stdout, stderr = self.locate("adjacent", *options, "--clip-gap-s", first_duration)
        self.assertEqual((code, stderr), (2, ""))
        report = json.loads(stdout)
        self.assertEqual(report["clip_start_gap_s"], first_duration)
        self.assertEqual(report["clip_durations_s"], [first_duration, 3])
        self.assertEqual(report["recording_duration_s"], first_duration + 3)
        self.assertEqual(report["outcome"], "no_supported_ridge")

        code, stdout, stderr = self.locate("timestamps", *options, "--second-start-utc",
                                          "2024-04-08T02:35:18.125+10:00")
        self.assertEqual((code, stderr), (2, ""))
        report = json.loads(stdout)
        self.assertEqual(report["clip_start_gap_s"], 60.125)
        self.assertEqual(report["recording_duration_s"], first_duration + 3)
        self.assertEqual(report["recording_span_s"], 63.125)

    def test_locate_shifts_independent_ridges_and_fits_one_clock_within_custom_bounds(self):
        gap = 91.25
        clock = 3
        trace_times = np.arange(3., 43., .25)
        emission_times = np.arange(43.)
        displacement = (emission_times - 23) * .00065
        rows = ["flight_id,time_s,latitude,longitude,altitude_ellipsoid_m\n"]
        detections = []
        for identifier, audio, duration, offset, lat, lon, frequency in (
                ("first-pass", self.first, 45, 0, np.full_like(displacement, .006), displacement, 120),
                ("second-pass", self.second, 48, gap, displacement, np.full_like(displacement, -.006), 220)):
            wavfile.write(audio, 8000, np.column_stack((np.tile(tone(400), duration // 3),
                                                       np.tile(tone(frequency), duration // 3))))
            local = (geodetic_to_ecef(lat, lon, 800) - geodetic_to_ecef(0, 0, 0))[:, [1, 2, 0]]
            times = emission_times + offset
            rows.extend(f"{identifier},{self.epoch + time},{latitude},{longitude},800\n"
                        for time, latitude, longitude in zip(times, lat, lon))
            curve = forward_curve(Track(identifier, times, local), (0, 0, 0))
            frequencies = frequency * np.interp(trace_times + offset + clock, curve.arrival_s, curve.ratio)
            event = Event((trace_times[0], trace_times[-1]), 25., (frequency - 2, frequency + 2, .25),
                          trace_points=np.column_stack((trace_times, frequencies)).tolist())
            proposal = {"band_hz": [frequency - 2, frequency + 2], "center_audio_s": 25.}
            detections.append(([event], {"selected": [proposal], "supported_proposals": [proposal], "rejected": []}))
        self.tracks.write_text("".join(rows))

        def detect(spec, sound_speed, *, max_events):
            self.assertEqual(max_events, 1)
            self.assertEqual(spec.t[0], .5)
            dominant = spec.f[np.argmax(spec.power.mean(axis=1))]
            if dominant == 120 and spec.t[-1] == 44.5:
                return detections[0]
            self.assertEqual((dominant, spec.t[-1]), (220, 47.5))
            return detections[1]

        options = ("--second-audio", self.second, "--channel", 1, "--area-width-km", 1)
        with (patch("aircraft_doppler.wide.detect_field_events", side_effect=detect) as detector,
              patch("aircraft_doppler.wide._write_json", wraps=_write_json) as write_json):
            _, stdout, stderr = self.locate("shared", *options, "--clip-gap-s", gap, "--time-radius-s", 4)
        self.assertEqual(stderr, "")
        self.assertEqual(detector.call_count, 2)
        written = {call.args[0].name: call.args[1] for call in write_json.call_args_list}
        report = json.loads(stdout)
        self.assertEqual(report["ridges_detected"], 2)
        self.assertEqual(report["version"], __version__)
        self.assertEqual(report["clip_durations_s"], [45, 48])
        self.assertEqual(report["recording_duration_s"], 93)
        self.assertEqual(report["clip_start_gap_s"], gap)
        self.assertEqual([clip["clip_start_offset_s"] for clip in report["audio_audit"]["clips"]], [0, gap])
        self.assertEqual([proposal["clip"] for proposal in report["audio_audit"]["selected"]], [1, 2])
        self.assertIn("second_audio", report["input_sha256"])
        for serialized, (events, _), offset in zip(written["detected_events.json"], detections, (0, gap)):
            event = events[0]
            np.testing.assert_allclose(serialized["window_s"], np.asarray(event.window_s) + offset)
            self.assertEqual(serialized["cpa_audio_s"], event.cpa_audio_s + offset)
            np.testing.assert_allclose(serialized["trace_points"], np.asarray(event.trace_points) + [offset, 0])
        best = written["inference.json"]["best_fit_diagnostic"]
        self.assertEqual(best["pair"], "first-pass|second-pass")
        self.assertAlmostEqual(best["clock_offset_s"], clock, delta=.125)
        self.assertLess(best["loss_hz2"], 1e-6)
        self.assertEqual((report["area_width_m"], report["clock_half_width_s"]), (1000, 4))
        grid = json.loads((self.root / "shared" / "evaluated-grid.json").read_text())
        self.assertEqual(grid["search_half_width_m"], 500)
        self.assertEqual(grid["stages"][0]["attempted_positions"], 9)
        for stage in grid["stages"]:
            self.assertTrue(all(abs(east) <= 500 and abs(north) <= 500 for east, north, *_ in stage["points"]))

        # At the equatorial origin the geoid is 17.2 m above WGS84.
        # A matching terrain estimate must reproduce the manual-height grid.
        auto = (*options, "--area-center", 0, 0, "auto", "--clip-gap-s", gap, "--time-radius-s", 4)
        payload = io.BytesIO(json.dumps({"elevation": [-17.2]*5}).encode())
        with (patch("aircraft_doppler.wide.detect_field_events", side_effect=detect),
              patch("aircraft_doppler.elevation.urlopen", return_value=payload)):
            _, stdout, stderr = self.locate("ground", *auto)
        self.assertEqual(stderr, "")
        self.assertEqual(json.loads(stdout)["terrain"]["height_ellipsoid_m"], 0)
        self.assertEqual((self.root/"ground"/"evaluated-grid.json").read_bytes(),
                         (self.root/"shared"/"evaluated-grid.json").read_bytes())
        self.assertIn("Copernicus", map_data(self.root/"ground"/"result-map.html")["terrain"]["attribution"])
        with (patch("aircraft_doppler.wide.detect_field_events", side_effect=detect),
              patch("aircraft_doppler.elevation.urlopen", side_effect=OSError())):
            code, stdout, stderr = self.locate("unavailable", *auto, "--published-reference", 0, 0)
        self.assertEqual((code, stderr), (2, ""))
        unavailable = json.loads(stdout)
        self.assertEqual(unavailable["status"], "height_unavailable")
        self.assertIsNone(unavailable["area_center_lat_lon_ellipsoid_m"][2])
        self.assertIsNone(unavailable["diagnostic_candidate"])
        self.assertNotIn("estimated_lat_lon", unavailable)

        for output, clip_gap, radius in (("tight-clock", gap, 1), ("wrong-gap", gap + 8, 12)):
            with self.subTest(output=output), patch("aircraft_doppler.wide.detect_field_events", side_effect=detect):
                code, stdout, stderr = self.locate(output, *options, "--clip-gap-s", clip_gap, "--time-radius-s", radius)
                self.assertEqual((code, stderr), (2, ""))
                report = json.loads(stdout)
                self.assertEqual(report["ridges_detected"], 2)
                self.assertEqual(report["clock_half_width_s"], radius)
                self.assertIsNone(report["diagnostic_candidate"])
                self.assertIn("common clock offset", report["abstention_reasons"][0])


if __name__ == "__main__":
    unittest.main()
