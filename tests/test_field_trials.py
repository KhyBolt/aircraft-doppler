"""Keep the benchmark's measurements separate from the simulated truth."""
import unittest
from unittest.mock import patch

import numpy as np

from aircraft_doppler.io import load_tracks
from benchmarks import field_trials as field


class MotionTrialsTest(unittest.TestCase):
    def test_reports_change_only_the_catalogue(self):
        clean, _, truth = field.render(7352, "turn")
        samples, rows, measured = field.render(7352, "turn", reports=True)
        np.testing.assert_array_equal(clean, samples)
        np.testing.assert_array_equal(truth[0], measured[0])
        self.assertEqual(truth[1:], measured[1:])
        self.assertTrue(any(row[-1] is None for row in rows))
        self.assertTrue(any(row[-1] is not None for row in rows))
        for _, _, lat, lon, height, speed, heading, climb in rows:
            self.assertEqual(lat, round(lat, 5))
            self.assertEqual(lon, round(lon, 5))
            self.assertAlmostEqual(height / 7.62, round(height / 7.62))
            if speed is None:
                self.assertEqual((heading, climb), (None, None))
            else:
                self.assertEqual(speed, round(speed))
                self.assertTrue(0 <= heading < 360)
                self.assertEqual(climb % 64, 0)

    def test_late_messages_leave_everything_else_intact(self):
        for regular, late in (("tone", "late"), ("turn", "turnlate")):
            a, good, _ = field.render(7353, regular, reports=True)
            b, delayed, _ = field.render(7353, late, reports=True)
            np.testing.assert_array_equal(a, b)
            delays = []
            for row, other in zip(good, delayed, strict=True):
                self.assertEqual(row[0], other[0])
                self.assertEqual(row[2:], other[2:])
                delays.append(other[1] - row[1])
            self.assertIn(0., delays)
            self.assertTrue(.4 <= max(delays) <= .95)

    def test_turn_stays_at_constant_horizontal_speed(self):
        times = np.arange(-40., 41.)
        start = np.array([100., -200., 1500.])
        velocity = np.array([80., 60., -1.5])
        pos = field._path(times, 0., start, velocity, np.zeros(3), .02)
        np.testing.assert_allclose(pos[40], start)
        speed = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
        np.testing.assert_allclose(speed, 100., atol=.002)
        np.testing.assert_allclose(pos[:, 2], start[2] + times * velocity[2])
        self.assertGreater(abs(pos[-1, 0] - start[0] - times[-1] * velocity[0]), 500.)

    def test_replacement_is_a_different_flight_and_control(self):
        _, _, (_, _, expected) = field.render(7354, "substitute", reports=True)

        def locate(wav, csv, start, area, output, **kwargs):
            self.assertEqual(area, (0., 0., 0.))
            self.assertEqual(start, field.START)
            self.assertEqual(set(kwargs), {"time_radius_s", "area_width_km", "weather"})
            tracks = load_tracks(csv)
            ids = {t.flight_id for t in tracks}
            self.assertIn(expected[0], ids)
            self.assertNotIn(expected[1], ids)
            self.assertEqual(len(ids), 12)
            self.assertTrue(all(t.observed_velocity is not None for t in tracks))
            return {"status": "supported_under_model", "ridges_detected": 2,
                    "estimated_audio_start_utc": start, "estimated_enu_m": np.zeros(3),
                    "estimated_pair": sorted(ids)[:2]}

        with patch.object(field, "locate_recording", locate):
            row = field.trial((7354, "substitute"), reports=True)
        self.assertTrue(row["false_release"])
        self.assertFalse(row["within_150m_with_pair"])
        self.assertFalse(row["right_pair"])

    def test_engine_controls_change_the_timing_or_the_catalogue_separately(self):
        for name in ("power", "cruise"):
            with self.subTest(name=name):
                sound, rows, truth = field.render(7412, name, reports=True)
                edited, same, _ = field.render(7412, name+"_edit", reports=True)
                swapped, other, _ = field.render(7412, name+"_substitute", reports=True)
                np.testing.assert_array_equal(sound, swapped)
                missing = truth[-1][1]
                ids = {r[0] for r in rows}
                self.assertNotIn(missing, {r[0] for r in other})
                self.assertEqual([r for r in rows if r[0] != missing],
                                 [r for r in other if r[0] in ids])
                self.assertEqual(rows, same)
                self.assertGreater(np.count_nonzero(sound != edited), 100)
