"""Falsification checks use only the selected audio traces and the supplied catalogue."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from aircraft_doppler.corroboration import split_trace
from aircraft_doppler.matching import Profile
from aircraft_doppler.physics import Track, forward_curve
from aircraft_doppler.search import Event
from aircraft_doppler.stability import check_stability, fit_pair, refine_pitch, survey_modes


def scene(clocks, slopes=(0., 0.), translation=None, source_hz=120., half_span_s=30.):
    tracks = []
    events = []
    observer = (500., -500., 0.)
    for i, (clock, slope) in enumerate(zip(clocks, slopes, strict=True)):
        mid = 42. + i*140.
        u = np.arange(-75., 76., 3.)
        xyz = np.column_stack((u*83., 550.+.1*u*u, 1230.+u))
        if i:
            xyz = xyz[:, [1, 0, 2]] * [-1., 1., 1.]
        track = Track(f"flight-{i}", u+mid, xyz)
        tracks.append(track)
        if translation is not None:
            tracks.append(Track(f"other-{i}", u+mid, xyz+translation))
        curve = forward_curve(track, observer)
        t = np.arange(-half_span_s, half_span_s+.1, .25)+mid
        emission = np.interp(t+clock, curve.arrival_s, curve.emission_s)
        source = source_hz+slope*(emission-emission[len(t)//2])
        hz = source*np.interp(t+clock, curve.arrival_s, curve.ratio)
        events.append(Event((t[0], t[-1]), mid, (source_hz-15., source_hz+15., .2),
                            trace_points=np.column_stack((t, hz)).tolist()))
    training, held = zip(*(split_trace(e.trace_points, field=True) for e in events))
    profile = Profile(tracks, events, field=True, trace_override=training, clock_half_s=12.)
    lattice = [(x, y, 0) for x in range(-2000, 2001, 500) for y in range(-2000, 2001, 500)]
    table = profile.table(lattice)
    return profile, held, lattice, table


class StabilityTests(unittest.TestCase):
    def test_survey_keeps_starts_on_the_far_sides_of_flights(self):
        from aircraft_doppler.stability import _survey_seeds

        # The first three starts are distinct but all on one side.
        x = np.array([0, 500, 1000, 1500, -1500, 2500])
        starts = np.column_stack((x, np.zeros((len(x), 3))))
        retained = [row[0] for row in _survey_seeds(starts)]
        self.assertEqual(retained, [0, 500, 1000, -1500, 2500])

    def test_sparse_report_timing_and_assignment_challenges(self):
        from benchmarks.field_trials import timing_trial, trial

        # The checked pair can fit a local minimum even when a different
        # flight would explain the second pass after an edit.
        for case in ((7110, "clock"), (7108, "substitute")):
            with self.subTest(case=case):
                row = trial(case, reports=True)
                self.assertEqual(row["ridges"], 2)
                self.assertEqual(row["status"], "abstained")
        self.assertTrue(trial((7100, "turnlate"), reports=True)["within_150m_with_pair"])

        # In the 5 s case two alternatives each move less than 400 m
        # from the shared fit, but more than 400 m from one another.
        self.assertTrue(timing_trial((7131, 0), reports=True)["within_150m_with_pair"])
        for seed, gap in ((7131, 5), (7100, 10), (7126, 20)):
            with self.subTest(seed=seed):
                row = timing_trial((seed, gap), reports=True)
                self.assertEqual(row["ridges"], 2)
                self.assertEqual(row["status"], "abstained")

    def test_sharp_minimum_outside_the_coarse_loss_margin_is_not_discarded(self):
        shift = np.array([750., 250., 0.])
        profile, _, _, table = scene((2., 2.), translation=shift, source_hz=240.)
        identity = "other-0|other-1"
        other = table[table.flight_pair == identity]
        self.assertGreater(other.loss_hz2.min(), table.iloc[0].loss_hz2+2.)
        _, modes = survey_modes(profile, table, 2000)
        rival = min((m for m in modes if m.identity == identity), key=lambda m: m.loss)
        assert_allclose(rival.xy, (1250., -250.), atol=.01)
        self.assertLess(rival.loss, 1.e-9)

    def test_prediction_must_survive_plausible_rivals_on_new_frames(self):
        from benchmarks.field_trials import trial

        # Street interference affects the fitted peaks, but the other
        # aircraft predicts the held frames better. A change in sound speed
        # also makes two distant locations almost tie in the windy case.
        for case in ((1109, "street"), (1020, "wind")):
            with self.subTest(case=case):
                row = trial(case)
                self.assertEqual(row["ridges"], 2)
                self.assertEqual(row["status"], "abstained")

    def test_between_cell_competitor_gets_the_same_continuous_fit(self):
        offset = np.array([630., 415., 0.])
        profile, held, lattice, table = scene((2., 2.), translation=offset)
        centers, modes = survey_modes(profile, table, 2000)
        expected = np.array([500., -500.])+offset[:2]
        other = min((m for m in modes if m.identity == "other-0|other-1"), key=lambda m: m.loss)
        assert_allclose(other.xy, expected, atol=.01)
        self.assertLess(other.loss, 1.e-9)
        self.assertIn((1125, -75, 0), centers)
        winner = fit_pair(profile, (0, 1), table.iloc[0], 2000)
        audit, reasons = check_stability(profile, (0, 1), winner, table, held, lattice, 2000, modes)
        self.assertFalse(audit["consistent"])
        self.assertTrue(any("Another flight pair" in message for message in reasons))

    def test_nearby_substitute_cannot_explain_the_held_out_pitch(self):
        from benchmarks.field_trials import render, trial

        # The microphone heard exactly the missing-flight case. Only the
        # catalogue changes, with another plane flying a similar course.
        audio, partial, _ = render(950, "missing")
        same, full, (_, _, labels) = render(950, "substitute")
        np.testing.assert_array_equal(audio, same)
        self.assertLess(set(partial), set(full))
        self.assertNotIn(labels[1], {row[0] for row in full})
        result = trial((950, "substitute"))
        self.assertEqual(result["ridges"], 2)
        self.assertEqual(result["status"], "abstained")

    def test_discontinuous_audio_rejected_when_the_best_local_fit_hides_a_cut(self):
        from benchmarks.field_trials import trial

        # An alternative below the first three survey starts predicts both
        # passes better with independent clocks and moves the fix over 1 km.
        row = trial((331, "clock"))
        self.assertEqual(row["ridges"], 2)
        self.assertEqual(row["status"], "abstained")
        self.assertFalse(row["released"])
        self.assertIsNone(row["distance_m"])

    def test_distant_cut_with_tied_predictions_cannot_verify_a_position(self):
        from benchmarks.field_trials import trial

        # A 31-second gap can move the fit by 1.93 km without changing
        # either flight. Independent clocks fit the training data much
        # better and predict the reserved blocks almost equally well.
        for weather in (None, "perturbed"):
            with self.subTest(weather=weather):
                row = trial((2023, "clock"), weather=weather)
                self.assertEqual(row["ridges"], 2)
                self.assertEqual(row["status"], "abstained")
                self.assertIsNone(row["distance_m"])

    def test_changing_speed_check_catches_false_locations_with_missing_tracks(self):
        from benchmarks.field_trials import trial

        # Both tones are still audible. A different pair of flights
        # previously passed verification 826 m and 924 m away.
        for case in ((5085, "missing"), (5180, "missing"), (2316, "substitute"), (2486, "substitute")):
            with self.subTest(case=case):
                row = trial(case)
                self.assertEqual(row["ridges"], 2)
                self.assertEqual(row["status"], "abstained")
                self.assertFalse(row["false_release"])

    def test_timing_checks_cover_both_location_and_flight_changes(self):
        from benchmarks.field_trials import timing_trial

        # Five seconds moved the fit 1.52 km along the same paths.
        # Two 20-second cuts moved the result more than a kilometre,
        # one by changing the chosen flights and one by shifting the clock.
        for seed, gap in [(3128, 5), (3016, 20), (3216, 20)]:
            with self.subTest(seed=seed, gap=gap):
                row = timing_trial((seed, gap))
                self.assertEqual(row["ridges"], 2)
                self.assertEqual(row["status"], "abstained")
                self.assertFalse(row["false_release"])

    def test_timing_trial_moves_only_the_second_pass(self):
        from benchmarks.field_trials import RATE, render, timing_trial

        original, rows, truth = render(3011, "tone")
        shifted, other_rows, other_truth = render(3011, "tone", gap_s=-5)
        self.assertEqual(rows, other_rows)
        assert_allclose(truth[0], other_truth[0])
        self.assertEqual(truth[1:], other_truth[1:])
        self.assertTrue(np.array_equal(original[:110*RATE], shifted[:110*RATE]))
        self.assertFalse(np.array_equal(original, shifted))
        clean = timing_trial((3011, 0))
        self.assertTrue(clean["within_150m_with_pair"])
        altered = timing_trial((3011, 5))
        self.assertEqual(altered["gap_s"], -5)
        self.assertFalse(altered["within_1km"])
        self.assertEqual(altered["false_release"], altered["released"])

    def test_a_refitted_speed_cannot_rescue_a_missing_flight(self):
        from benchmarks.field_trials import trial

        # An unrelated flight passes the relaxed pitch check after refitting
        # sound speed. Its pitch at the reported position is inconsistent.
        row = trial((678, "missing"))
        self.assertEqual(row["ridges"], 2)
        self.assertEqual(row["status"], "abstained")
        self.assertFalse(row["false_release"])
        self.assertIsNone(row["distance_m"])

    def test_duplicate_paths_between_survey_points_cannot_identify_a_pair(self):
        from benchmarks.field_trials import trial

        row = trial((303, "ambiguous"))
        self.assertEqual(row["ridges"], 2)
        self.assertEqual(row["status"], "abstained")
        self.assertFalse(row["released"])

    def test_shared_clock_survives_more_permissive_models(self):
        profile, held, lattice, table = scene((2.2, 2.2))
        indices = (0, 1)
        win = fit_pair(profile, indices, table.iloc[0], 2000)
        assert_allclose(win[["x_m", "y_m", "clock_offset_s"]].to_numpy(float), [500., -500., 2.2], atol=.01)
        audit, reasons = check_stability(profile, indices, win, table, held, lattice, 2000)
        self.assertEqual(reasons, [])
        self.assertTrue(audit["consistent"])
        self.assertEqual(len(audit["pitch_residuals"]), 2)
        self.assertEqual(len(audit["sound_speed_pitch_residuals"]), 2)

    def test_a_cut_cannot_be_corrected_by_reporting_a_different_location(self):
        profile, held, lattice, table = scene((-8., 8.))
        win = table.iloc[0]
        audit, reasons = check_stability(profile, (0, 1), win, table, held, lattice, 2000)
        self.assertTrue(any("clock" in r.lower() for r in reasons))
        self.assertFalse(audit["consistent"])
        self.assertAlmostEqual(audit["separate_clocks"]["difference_s"], 16., delta=.1)
        self.assertNotIn("estimated_lat_lon", audit)

    def test_failed_stress_fit_is_not_reported_as_confirmation(self):
        profile, held, lattice, table = scene((2., 2.))
        with patch("aircraft_doppler.stability._Pair.solve", return_value=None):
            audit, reasons = check_stability(profile, (0, 1), table.iloc[0], table, held, lattice, 2000)
        self.assertFalse(audit["consistent"])
        self.assertTrue(any("converge" in reason for reason in reasons))

    def test_persistent_sub_bin_mismatch_in_a_clean_recording(self):
        profile, held, lattice, table = scene((2., 2.))
        # A structured error below the per-window noise floor is detectable
        # across a full clean pass. An isolated interruption is different.
        for index, (times, hz) in enumerate(t.T for t in profile.traces):
            hz += .18*np.sin(.23*times)
            for block in held[index]:
                block[:, 1] += .18*np.sin(.23*block[:, 0])
        win = fit_pair(profile, (0, 1), table.iloc[0], 2000)
        audit, reasons = check_stability(profile, (0, 1), win, table, held, lattice, 2000)
        self.assertTrue(any("persistent pitch" in reason for reason in reasons))
        self.assertFalse(audit["consistent"])

    def test_one_short_outlier_cannot_set_the_noise_tolerance(self):
        profile, held, lattice, table = scene((2., 2.))
        held[0][0][0, 1] += 2.
        audit, reasons = check_stability(profile, (0, 1), table.iloc[0], table, held, lattice, 2000)
        self.assertTrue(audit["consistent"], reasons)
        self.assertLess(audit["pitch_residuals"][0]["limit_hz"], .1)

    def test_plausible_sound_speed_change_reverses_the_assignment(self):
        # At a fixed speed of sound the slightly slower, closer aircraft
        # nearly reproduces the true delay. A small weather correction makes
        # the original tracks agree more closely than these decoys.
        observer = np.array([0., 0., 0.])
        tracks, events = [], []
        for i in range(2):
            mid = 52.+i*130.
            u = np.arange(-80., 81., 2.)
            xyz = np.column_stack((105.*u, 1050.+.08*u*u, 1300.+2*u))
            if i:
                xyz = xyz[:, [1, 0, 2]] * [1, -1, 1]
            actual = Track(f"actual{i}", u+mid, xyz)
            nearer = xyz*343./349.
            nearer[:, i] += 2.*np.sin(u/6.)
            tracks.extend([actual, Track(f"decoy{i}", u+mid, nearer)])
            curve = forward_curve(actual, observer, c=349.)
            ts = np.arange(-35., 35., .25)+mid
            hz = 132.*np.interp(ts, curve.arrival_s, curve.ratio)
            events.append(Event((ts[0], ts[-1]), mid, (110., 150., .2),
                                trace_points=np.column_stack((ts, hz)).tolist()))
        train, held = zip(*(split_trace(e.trace_points, field=True) for e in events))
        profile = Profile(tracks, events, field=True, trace_override=train, clock_half_s=12.)
        lattice = [(0, 0, 0)]
        table = profile.table(lattice)
        win = fit_pair(profile, (0, 1), table.iloc[0], 2000)
        self.assertEqual(win.flight_pair, "decoy0|decoy1")
        audit, reasons = check_stability(profile, (0, 1), win, table, held, lattice, 2000)
        self.assertFalse(audit["consistent"])
        self.assertTrue(any("speed of sound" in r for r in reasons))

    def test_same_flights_at_a_distant_shared_clock_solution(self):
        # A mirror track geometry can be missed between the coarse grid rows.
        # Here both horizontal flight paths lie on y=0; reflection over this
        # line leaves every range rate exactly unchanged.
        tracks, events = [], []
        for i, v in enumerate((100., -75.)):
            u = np.arange(-85., 86., 2.)
            t = u+50.+140.*i
            xyz = np.column_stack((v*u, 0.*u, 900.+.5*u))
            track = Track(f"t{i}", t, xyz)
            tracks.append(track)
            curve = forward_curve(track, (150., 680., 0.))
            ts = np.arange(-32., 32., .25)+50.+140.*i
            hz = 110*np.interp(ts+2.2, curve.arrival_s, curve.ratio)
            events.append(Event((ts[0], ts[-1]), 50.+140.*i, (90., 125., .2),
                                trace_points=np.column_stack((ts, hz)).tolist()))
        train, held = zip(*(split_trace(e.trace_points, field=True) for e in events))
        profile = Profile(tracks, events, field=True, trace_override=train, clock_half_s=12.)
        sparse = [(150, 675, 0), (0, -500, 0)]
        table = profile.table(sparse)
        win = fit_pair(profile, (0, 1), table.iloc[0], 2000)
        audit, reasons = check_stability(profile, (0, 1), win, table, held, sparse, 2000)
        self.assertFalse(audit["consistent"])
        self.assertTrue(any("same flights" in reason for reason in reasons))

    def test_small_engine_trend_is_locked_before_seeing_any_reserved_block(self):
        profile, held, _, table = scene((2., 2.), (.003, -.003), source_hz=320., half_span_s=49.)
        winner = fit_pair(profile, (0, 1), table.iloc[0], 2000)
        raw = profile.traces[0].copy()
        check = held[0][0].copy()
        fit, traces, blocks, audit = refine_pitch(profile, (0, 1), winner, held, 2000)
        assert_allclose((fit.x_m, fit.y_m), (500., -500.), atol=2.)
        self.assertEqual(fit.flight_pair, winner.flight_pair)
        self.assertLess(fit.loss_hz2, winner.loss_hz2)
        assert_allclose(audit["emitted_slopes_hz_s"], (.003, -.003), atol=.0005)
        self.assertGreater(audit["position_shift_m"], 5.)
        assert_allclose(profile.traces[0], raw)
        assert_allclose(held[0][0], check)

        # Alter a reserved measurement. Only its corrected value may change.
        held[0][0][:, 1] += .5
        other, training, reserved, details = refine_pitch(profile, (0, 1), winner, held, 2000)
        self.assertEqual(details, audit)
        self.assertTrue(other.equals(fit))
        assert_allclose(training[0], traces[0])
        assert_allclose(reserved[0][0][:, 1], blocks[0][0][:, 1]+.5)

    def test_slow_change_across_a_long_pass_can_correct_more_than_one_cell(self):
        profile, held, _, table = scene((2., 2.), (.012, -.012), source_hz=320., half_span_s=49.)
        win = fit_pair(profile, (0, 1), table.iloc[0], 2000)
        fit, _, _, audit = refine_pitch(profile, (0, 1), win, held, 2000)
        self.assertGreater(np.hypot(win.x_m-500., win.y_m+500.), 25.)
        self.assertLess(np.hypot(fit.x_m-500., fit.y_m+500.), 10.)
        self.assertGreater(audit["position_shift_m"], 25.)
        self.assertEqual(fit.flight_pair, win.flight_pair)

    def test_a_jump_or_a_reversal_is_not_a_sustained_pitch_change(self):
        from aircraft_doppler.stability import _sustained_trend

        t = np.arange(90.)
        ratio = 1. - t / 300.
        curve = (t + 4., ratio)

        def follows(hz):
            return _sustained_trend(t, hz * ratio, t, curve, 4., .02, .1)

        self.assertTrue(follows(100. + .02*t))
        self.assertFalse(follows(100. + (t >= 45.)))
        rise = 100. + .02*t
        rise[30:60] = rise[30:60][::-1]
        self.assertFalse(follows(rise))

    def test_flat_short_or_too_steep_traces_keep_the_original_fit(self):
        for slope, half_span in ((0., 49.), (.003, 19.), (.045, 49.)):
            with self.subTest(slope=slope):
                profile, held, _, table = scene((2., 2.), (slope, -slope), source_hz=320.,
                                                half_span_s=half_span)
                win = fit_pair(profile, (0, 1), table.iloc[0], 2000)
                self.assertIsNone(refine_pitch(profile, (0, 1), win, held, 2000))

    def test_similar_tracks_power_change_and_small_timing_edits(self):
        from benchmarks.field_trials import timing_trial, trial

        for case in ((7879, "substitute"), (7945, "substitute"), (7403, "power"),
                     (8425, "power_turn"), (8629, "power_turn"), (8696, "cruise_edit"), (7132, "late")):
            with self.subTest(case=case):
                self.assertEqual(trial(case, reports=True)["status"], "abstained")
        for case in ((8016, 5), (8076, 10), (8148, 10)):
            with self.subTest(case=case):
                self.assertEqual(timing_trial(case, reports=True)["status"], "abstained")
