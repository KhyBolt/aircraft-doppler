"""Local field intake. Render phases from travel time, independently of the detector."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from aircraft_doppler.audio import make_spectrogram
from aircraft_doppler.corroboration import split_trace
from aircraft_doppler.detection import detect_field_events
from aircraft_doppler.intake import _lat_lon, _local_frame, locate_recording
from aircraft_doppler.wide import FIELD_STFT, _clip_events

RATE = 2000
START = "2024-04-07T16:34:18Z"
EPOCH = 1712507658


def recording(include_flights=True):
    rng = np.random.default_rng(12248)
    times = np.arange(250 * RATE)/RATE
    noise = rng.normal(0, .054, len(times))
    noise += .055*np.sin(2*np.pi*120*times) + .025*np.sin(2*np.pi*240*times)
    # A short broadband interruption between the passes.
    noise[105*RATE:112*RATE] *= 3
    receiver = np.array([275., -150., 0.])
    if not include_flights:
        return noise, receiver, []
    flights = []
    for mid, frequency, v, base in (
        (45., 124., (76., 0., 0.), (0., 450., 1050.)),
        (183., 130., (0., -72., 0.), (550., 0., 980.)),
    ):
        active = abs(times-mid) < 55
        arrival = times[active] - 2.25
        emission = arrival.copy()
        for _ in range(15):
            delta = base + (emission-mid)[:, None]*v - receiver
            emission = arrival - np.linalg.norm(delta, axis=1)/343.
        u = emission-mid
        phase = 2*np.pi*frequency*emission
        # No audible fundamental. Different overtones dominate the approach
        # and departure, so no one narrow frequency band has the whole pass.
        fade = np.exp(-(u/34)**8)
        blend = (1 + np.tanh(u/5))/2
        noise[active] += fade*(.070*((1-blend)*np.sin(2*phase) + blend*np.sin(4*phase+.3))
                               + .045*np.cos(3*phase) + .022*np.cos(5*phase+.6))
        track_t = mid + np.arange(-60, 61, 3)
        flights.append((track_t, base + (track_t-mid)[:, None]*v))
    return noise, receiver, flights


class FieldAudioTests(unittest.TestCase):
    def test_quiet_channel_padding_preserves_the_pitch_measurements(self):
        from aircraft_doppler.measurement import ideal_received_frequency

        audio, _, _ = recording()
        first = audio[:110 * RATE]
        padded = np.pad(first, (0, 190 * RATE))
        events, _ = detect_field_events(make_spectrogram(padded, RATE, **FIELD_STFT))
        self.assertEqual(len(events), 1)
        trace = np.asarray(events[0].trace_points)
        self.assertLess(trace[-1, 0], 110)
        slant = np.hypot(600., 1050.)
        heard = 45 + 275./76 + 2.25 + slant/343
        expected = ideal_received_frequency(trace[:, 0], 76., slant, 124., heard, 343.)
        self.assertGreater(len(trace), 150)
        self.assertLess(np.sqrt(np.mean((trace[:, 1] - expected)**2)), .05)
        silence = np.zeros_like(first)
        events, _ = detect_field_events(make_spectrogram(silence, RATE, **FIELD_STFT))
        self.assertEqual(events, [])

    def test_missing_fundamental_and_changing_harmonics(self):
        audio, _, _ = recording()
        events, audit = detect_field_events(make_spectrogram(audio, RATE, **FIELD_STFT))
        self.assertEqual(len(events), 2)
        for event, target, diagnostic in zip(events, (124, 130), audit["selected"], strict=True):
            self.assertEqual(diagnostic["method"], "harmonics")
            self.assertAlmostEqual(diagnostic["initial_ideal_fit"]["f0_hz"], target, delta=1)
            train, blocks = split_trace(event.trace_points)
            self.assertGreaterEqual(len(train), 32)
            self.assertGreaterEqual(len(blocks), 3)

    def test_stationary_hum_and_broadband_noise_abstain(self):
        audio, _, _ = recording(False)
        events, _ = detect_field_events(make_spectrogram(audio, RATE, **FIELD_STFT))
        self.assertEqual(events, [])

    def test_stereo_fallback_preserves_time_and_deduplicates_the_same_pass(self):
        audio, _, _ = recording()
        first = audio.copy()
        first[110*RATE:] = 0.
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder)/"duplicate.wav"
            stereo = np.column_stack((first, -first))
            wavfile.write(wav, RATE, np.rint(stereo*32767).astype(np.int16))
            events, audit, duration = _clip_events(wav, None, None, 4)
            self.assertEqual(audit["channels_checked"], [0, 1])
            self.assertEqual(duration, len(audio)/RATE)
            self.assertEqual(len(events), 1)
            self.assertAlmostEqual(events[0].cpa_audio_s, 54., delta=2)

            stereo[:, 0] = audio
            wavfile.write(wav, RATE, np.rint(stereo*32767).astype(np.int16))
            events, audit, _ = _clip_events(wav, None, None, 4)
            self.assertEqual(audit["channels_checked"], [0])
            self.assertEqual(len(events), 2)
            events, audit, _ = _clip_events(wav, 1, None, 4)
            self.assertEqual(audit["channels_checked"], [1])
            self.assertEqual(len(events), 1)

    def test_pass_spanning_two_analysis_chunks_counts_once_on_the_recording_clock(self):
        clip, _, _ = recording()
        # Both ten-minute chunks see the first flyover in their overlap.
        audio = np.pad(clip, (500*RATE, 0))
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder)/"long.wav"
            wavfile.write(wav, RATE, np.rint(audio*32767).astype(np.int16))
            events, audit, duration = _clip_events(wav, 0, None, 4, offset_s=1200.)
        self.assertEqual(duration, 750.)
        self.assertEqual(len(events), 2)
        self.assertEqual(len(audit["selected"]), 2)
        # Account for the along-track displacement, sound delay and clock.
        heard = [45.+275/76+np.hypot(600, 1050)/343, 183.+150/72+np.hypot(275, 980)/343]
        for event, target in zip(events, heard, strict=True):
            self.assertAlmostEqual(event.cpa_audio_s, 1700.+target+2.25, delta=1.)
            self.assertEqual(event.window_s[0], event.trace_points[0][0])
            self.assertEqual(event.window_s[1], event.trace_points[-1][0])

    def test_moving_pitch_crossing_louder_stepped_motor(self):
        t = np.arange(140*RATE)/RATE
        u = t-61.
        rng = np.random.default_rng(171)
        engine = np.select([u < -9, u < 16], [159., 132.], default=109.)
        traffic = .10*np.cos(2*np.pi/RATE*np.cumsum(engine))*np.exp(-(u/41)**8)
        traffic += .06*np.sin(2*np.pi*(100*u + .5*u*u))*np.exp(-(u/30)**4)
        traffic += rng.normal(0., .05, len(t))
        events, _ = detect_field_events(make_spectrogram(traffic, RATE, **FIELD_STFT))
        self.assertEqual(events, [])
        # Generate the phase at emission, then sample on the arrival clock.
        arrival = t + np.hypot(88.*u, 1500.)/343.
        emitted = np.interp(t, arrival, u)
        flight = .043*np.sin(2*np.pi*128.*emitted)*np.exp(-(emitted/33.)**8)
        events, _ = detect_field_events(make_spectrogram(traffic+flight, RATE, **FIELD_STFT))
        self.assertEqual(len(events), 1)
        frame, pitch = np.asarray(events[0].trace_points).T
        reference = np.interp(frame, t, np.gradient(emitted)*RATE*128.)
        self.assertLess(np.sqrt(np.mean((pitch-reference)**2)), .5)
        self.assertGreater(np.ptp(frame), 45.)

    def test_whole_recording_with_decoys_and_wrong_time(self):
        audio, truth, flights = recording()
        origin, axes = _local_frame((0., 0., 0.))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root/"unknown.wav"
            wavfile.write(wav, RATE, np.rint(audio*32767).astype(np.int16))
            tracks = root/"flights.csv"
            with tracks.open("w", encoding="utf-8") as stream:
                stream.write("flight_id,time_s,latitude,longitude,altitude_ellipsoid_m\n")
                for i, (t, points) in enumerate(flights):
                    for j, shift in enumerate(((0, 0, 0), (150, 800, 950), (600, 0, 1750))):
                        xyz = (points+shift) @ axes + origin
                        for sec, (lat, lon), h in zip(t, _lat_lon(xyz), np.linalg.norm(xyz, axis=1)-6378137.):
                            stream.write(f"flight-{i}-{j},{EPOCH + sec},{lat},{lon},{h}\n")
            result = locate_recording(wav, tracks, START, (0, 0, 0), root/"good",
                                      area_width_km=2, time_radius_s=15)
            self.assertEqual(result["status"], "supported_under_model", result["abstention_reasons"])
            self.assertLess(np.linalg.norm(result["estimated_enu_m"]-truth), 50)
            self.assertEqual(result["estimated_pair"], ["flight-0-0", "flight-1-0"])
            split = np.zeros((len(audio), 2))
            split[:110*RATE, 0] = audio[:110*RATE]
            split[110*RATE:, 1] = audio[110*RATE:]
            wavfile.write(wav, RATE, np.rint(split*32767).astype(np.int16))
            with patch("__main__.__file__", "<stdin>", create=True), \
                    patch("aircraft_doppler.wide.Profile.pool") as pool:
                stereo = locate_recording(wav, tracks, START, (0, 0, 0), root/"split",
                                          area_width_km=2, time_radius_s=15, workers=2)
                pool.assert_not_called()
            self.assertEqual(stereo["status"], "supported_under_model", stereo["abstention_reasons"])
            self.assertLess(np.linalg.norm(stereo["estimated_enu_m"]-truth), 50)
            self.assertEqual([d["channel"] for d in stereo["audio_audit"]["selected"]], [0, 1])
            self.assertIsNone(stereo["channel"])
            wrong = locate_recording(wav, tracks, "2024-04-07T17:34:18Z", (0, 0, 0),
                                     root/"wrong", area_width_km=2, time_radius_s=15)
            self.assertEqual(wrong["status"], "abstained")
            self.assertNotIn("estimated_lat_lon", wrong)
