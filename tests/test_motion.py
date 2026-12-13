"""Independent checks on flight measurements before any audio fitting."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import CubicSpline

from aircraft_doppler.motion import (
    _adjust_positions, _correct_along_track, _local_motion, fit_positions,
)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(49.) * 4
        self.rate = np.array([85., -12., 1.])
        self.start = np.array([-1400., 1200., 500.])
        self.v = np.tile(self.rate, (len(self.t), 1))
        self.p = self.start + self.t[:, None] * self.rate

    def test_late_reports_including_two_in_a_row_and_a_missing_speed(self):
        stamps = self.t.copy()
        stamps[[7, 16, 17, 26, 33, 40]] += .75
        rates = self.v.copy()
        rates[7] = np.nan
        rates_before = rates.copy()
        expected = self.start + stamps[:, None] * self.rate
        original = self.p.copy()
        corrected = _correct_along_track(stamps, self.p, rates)
        assert_array_equal(corrected[:, 2], self.p[:, 2])
        assert_allclose(corrected[:, :2], expected[:, :2], atol=2.)
        fitted, count = fit_positions(stamps, self.p, rates)
        assert_allclose(fitted, expected, atol=1.)
        self.assertEqual(count, len(self.t) - 3)
        assert_array_equal(rates, rates_before)
        assert_array_equal(self.p, original)

    def test_no_clock_repair_for_steady_bias_reverse_motion_or_missing_speeds(self):
        for rates in (None, np.full_like(self.v, np.nan), self.v * 1.08, -self.v):
            assert_array_equal(_correct_along_track(self.t, self.p, rates), self.p)
        sparse = self.v.copy()
        sparse[9:20] = np.nan
        stamps = self.t.copy()
        stamps[15] += .8
        assert_array_equal(_correct_along_track(stamps, self.p, sparse), self.p)
        stamps[15] += 1.5
        assert_array_equal(_correct_along_track(stamps, self.p, self.v), self.p)

    def test_short_or_unsupported_windows_leave_the_fallback_unchanged(self):
        fallback = self.p - 1.
        sparse = self.v.copy()
        sparse[::2] = np.nan
        sparse[1::4] = np.nan
        for times, rates in ((self.t * 2, self.v), (self.t * .01, self.v),
                             (self.t, sparse), (self.t[:8], self.v)):
            n = len(times)
            actual = _local_motion(times, self.p[:n], rates[:n], fallback[:n])
            assert_array_equal(actual, fallback[:n])
        fitted, count = fit_positions(self.t[:4], self.p[:4], None)
        self.assertEqual(count, 0)
        assert_array_equal(fitted, self.p[:4])

    def test_constant_acceleration_and_missing_reports(self):
        acceleration = np.array([.05, .25, .01])
        rates = self.v + self.t[:, None] * acceleration
        truth = self.p + .5 * self.t[:, None]**2 * acceleration
        fitted, _ = fit_positions(self.t, truth, rates)
        assert_allclose(fitted, truth, atol=1e-5)

        rng = np.random.default_rng(3187)
        noisy = truth + rng.normal(size=truth.shape) * [4., 4., 2.]
        measured = rates + rng.normal(size=rates.shape) * [.35, .35, .4]
        measured[::7] = np.nan
        first, _ = _adjust_positions(self.t, noisy, measured)
        fitted, _ = fit_positions(self.t, noisy, measured)
        self.assertLess(np.linalg.norm(fitted - truth), np.linalg.norm(first - truth))

        def speed_error(points):
            spline = CubicSpline(self.t, points, bc_type="natural")
            return np.linalg.norm(spline(self.t[2:-2], 1) - rates[2:-2])

        self.assertLess(speed_error(fitted), .5 * speed_error(first))

    def test_turn_is_not_pulled_into_a_straight_line(self):
        omega = .025
        a = omega * self.t
        pos = np.column_stack((np.sin(a), 1 - np.cos(a), 0. * a)) * (90. / omega)
        rate = np.column_stack((np.cos(a), np.sin(a), 0. * a)) * 90.
        assert_array_equal(_correct_along_track(self.t, pos, rate), pos)
        fitted, _ = fit_positions(self.t, pos, rate)
        assert_allclose(fitted[2:-2], pos[2:-2], atol=2.)
        assert_allclose(_local_motion(self.t, pos, -rate, pos), pos, atol=1e-7)

    def test_turn_across_the_heading_boundary_with_irregular_reports(self):
        # A steady turn through the negative x direction crosses +/- pi.
        t = np.cumsum(np.resize([2., 6., 3., 5.], 43))
        t -= t[len(t)//2]
        for omega in (-.018, .018):
            with self.subTest(omega=omega):
                a = omega*t
                r = 90./omega
                xyz = np.column_stack((-r*np.sin(a), r*(np.cos(a)-1.), 850.+.9*t))
                velocity = np.column_stack((-90.*np.cos(a), -90.*np.sin(a), np.full_like(t, .9)))
                velocity[3::6] = np.nan
                fallback = xyz + [4., 2., 3.]
                fitted = _local_motion(t, xyz, velocity, fallback, 23)
                assert_allclose(fitted, xyz, atol=1.e-7)
                assert_array_equal(_local_motion(t, xyz, -velocity, fallback, 23), fallback)
                velocity[::2] = np.nan
                assert_array_equal(_local_motion(t, xyz, velocity, fallback, 23), fallback)
