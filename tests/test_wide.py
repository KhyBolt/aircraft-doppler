import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from aircraft_doppler.physics import Track, forward_curve
from aircraft_doppler.search import Event
from aircraft_doppler.matching import CLOCKS, Profile, _trace_loss, _minima, BudgetExceeded, _deadline_check
from aircraft_doppler.wide import _modes, _best_fit, _score_stage, evaluate, infer, run


class WideSyntheticTests(unittest.TestCase):
    def test_parallel_scoring_preserves_order_counts_and_overlapping_stages(self):
        t = np.arange(80.)
        flight = Track("test", t, np.column_stack((70*t, 8*t, 925+0*t)))
        obs = [(s, 118.-s*.34) for s in np.arange(10, 55.1, .5)]
        event = Event((10., 55.), 27., (85., 130., .2), trace_points=obs)
        serial, parallel = (Profile([flight], [event], clock_half_s=2, field=True) for _ in range(2))
        with tempfile.TemporaryDirectory() as tmp, parallel.pool(2) as pool:
            for i in (0, 10):
                points = [(x, -100, 0) for x in range(i, i+40)]
                expected = serial.table(points)
                actual = _score_stage(parallel, points, Path(tmp), 25, pool)
                pd.testing.assert_frame_equal(expected, actual)
                self.assertEqual(serial.audit, parallel.audit)
        self.assertEqual(len(parallel.cache), 50)

    def test_field_clock_search_matches_exhaustive_fits_with_gaps_and_decoys(self):
        rng = np.random.default_rng(83704)
        here = (225, -150, 0)
        tracks, events, training = [], [], []
        for i, start in enumerate((0., 108.242, 231.)):
            times = start + np.arange(-24., 81., 2.)
            for j in range(4):
                p = np.column_stack((np.full_like(times, 880 + j*12),
                                    (90 + i)*(times-start-24), np.full_like(times, 925 + j*38)))
                tracks.append(Track(f"segment-{i}-{j}", times, p, aircraft_id=f"plane-{i}-{j}"))
            curve = forward_curve(tracks[-1], here)
            t = start + np.arange(1., 56., .5)
            f = (117+i)*np.interp(t+2.375, curve.arrival_s, curve.ratio)
            obs = np.column_stack((t, f+rng.normal(0, .03, len(t))))
            training.append(obs[8:-8:3])
            events.append(Event((t[0], t[-1]), t[53], (110, 124, .2), trace_points=obs.tolist()))
        field = Profile(tracks, events, clock_half_s=6, trace_override=training, field=True)
        grid = np.arange(-6., 6.125, .125)
        for pos in (here, (0, 0, 0), (1500, -900, 0)):
            choices = {}
            for i, event in enumerate(events):
                for track in tracks[4*i:4*i+4]:
                    curve = forward_curve(track, pos)
                    choices[track.flight_id] = _trace_loss(
                        (curve.arrival_s, curve.ratio), training[i], event.f0_hz[:2], grid, event.window_s)[0]
            expected = {}
            for a, sa in choices.items():
                for b, sb in choices.items():
                    if a.split("-")[1] < b.split("-")[1]:
                        total = (sa + sb)/2
                        expected[a+"|"+b] = (total.min(), grid[np.argmin(total)])
            best = min(value[0] for value in expected.values())
            observed = {r.flight_pair: (r.loss_hz2, r.clock_offset_s)
                        for r in field.table([pos]).itertuples()}
            self.assertTrue(observed)
            for key, value in expected.items():
                if value[0] <= best + 2:
                    assert_allclose(observed[key], value, atol=1e-9)

    def test_partial_training_data_cannot_drop_an_event(self):
        obs = np.array([[1., 100.], [1.5, 99.5], [2., 99.], [3., 98.]])
        event = Event((1., 3.), 2., (90., 110., .2), trace_points=obs.tolist())
        with self.assertRaisesRegex(ValueError, "per event"):
            Profile([], [event, event], trace_override=[obs], field=True)

    def test_pair_search_seeds_shared_subsecond_interval(self):
        observer = (0, 0, 0)
        tracks = []
        events = []
        for index, start in enumerate((0., 100.)):
            times = start + np.arange(33.)
            track = Track(f"pass-{index}", times, np.column_stack((75*(times-start-16),
                          np.full_like(times, 900+300*index), np.full_like(times, 800))))
            curve = forward_curve(track, observer)
            audio_times = np.linspace(curve.arrival_s[0]-.3, curve.arrival_s[-1]-.7, 52)
            frequencies = 120*np.interp(audio_times+.5, curve.arrival_s, curve.ratio)
            tracks.append(track)
            events.append(Event((audio_times[0], audio_times[-1]), audio_times[26], (115, 125, .2),
                                trace_points=np.column_stack((audio_times, frequencies)).tolist()))
        winner = Profile(tracks, events, clock_half_s=1).table([observer]).iloc[0]
        fine = Profile(tracks, events, clock_half_s=1, field=True).table([observer]).iloc[0]
        self.assertAlmostEqual(fine.loss_hz2, 0.)
        self.assertAlmostEqual(fine.clock_offset_s, .5)
        self.assertEqual(winner.flight_pair, "pass-0|pass-1")
        self.assertAlmostEqual(winner.clock_offset_s, .5)
        self.assertAlmostEqual(winner.loss_hz2, 0)
        second = events[1]
        shifted_trace = np.asarray(second.trace_points) + [-.5, 0]
        events[1] = Event((second.window_s[0]-.5, second.window_s[1]-.5), second.cpa_audio_s-.5,
                          second.f0_hz, trace_points=shifted_trace.tolist())
        self.assertFalse(Profile(tracks, events[1:], clock_half_s=1).table([observer]).empty)
        self.assertTrue(Profile(tracks, events, clock_half_s=1).table([observer]).empty)
        self.assertTrue(Profile(tracks, events, clock_half_s=1, field=True).table([observer]).empty)

    def test_global_clock_bounds_and_exact_frequency_profile(self):
        self.assertEqual(len(CLOCKS),161)
        self.assertEqual(tuple(CLOCKS[[0,-1]]),(-80.,80.))
        arrival = np.arange(20.,50.)
        ratio = 1-.009*(arrival-33)
        times = np.arange(25.,33.)
        target_clock,f = 5,120.
        obs = np.column_stack((times,f*np.interp(times+target_clock,arrival,ratio)))
        grid = np.array([-8.,-1.,5.,8.])
        loss,f0 = _trace_loss((arrival,ratio),obs,(100.,125.),grid)
        self.assertTrue(np.isinf(loss[0]))
        self.assertEqual(int(np.argmin(loss)),2)
        self.assertAlmostEqual(loss[2],0)
        self.assertAlmostEqual(f0[2],f)
        _, bounded = _trace_loss((arrival,ratio),obs,(100.,110.),grid)
        self.assertEqual(bounded[2],110.)

    def test_clock_basins_allow_an_inclusive_global_end(self):
        assert_allclose(_minima(np.array([5.,9.,4.,6.,1.])),[4,2,0])
        self.assertEqual(len(_minima(np.array([np.inf,np.inf]))),0)

    def test_one_event_honors_the_requested_clock_prior(self):
        time_s = np.arange(100., 260.)
        track = Track("pass", time_s, np.column_stack((75 * (time_s - 178),
                      np.full_like(time_s, 1000), np.full_like(time_s, 800))))
        observer = (0, 0, 0)
        curve = forward_curve(track, observer)
        audio_t = np.arange(10., 40., .5)
        observed = 120 * np.interp(audio_t + 160, curve.arrival_s, curve.ratio)
        event = Event((audio_t[0], audio_t[-1]), 22, (110, 130, .2),
                      trace_points=np.column_stack((audio_t, observed)).tolist())
        self.assertTrue(Profile([track], [event]).table([observer]).empty)
        recovered = Profile([track], [event], clock_center_s=155, clock_half_s=5).table([observer]).iloc[0]
        self.assertEqual(recovered.flight_pair, "pass")
        self.assertEqual(recovered.clock_offset_s, 160)
        self.assertAlmostEqual(recovered.loss_hz2, 0)
        self.assertAlmostEqual(recovered.event_1_source_hz, 120)

    def test_no_top_pair_quota_drops_viable_distant_alternatives(self):
        points = [(0,0,0), (2000,0,0), (0,2000,0), (2000,2000,0), (-2000,2000,0)]
        table = pd.DataFrame([(*q,.01+i*.01,f"pair_{i}") for i,q in enumerate(points)],
                             columns=["x_m","y_m","z_m","loss_hz2","flight_pair"])
        retained = _modes(table,points,500,0,600,.5)
        self.assertEqual(set(retained),set(points))

    def test_control_evaluation_preserves_abstention(self):
        report = {"status": "abstained","abstention_reasons":["multiple modes"]}
        truth = {"stationary_virtual_receiver_xyz_m":[0,0,0],"clock_offset_s":3,
                 "expected_outcome":"abstain","correct_flight_pair":"independent"}
        score = evaluate(report,truth)
        self.assertIsNone(score["position_error_m"])
        self.assertTrue(score["expected_behavior_observed"])

    def test_deadline_checkpoint_marks_partial_as_unverified(self):
        with self.assertRaises(BudgetExceeded):
            _deadline_check(0)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"out"
            with patch("aircraft_doppler.wide._deadline_check",side_effect=BudgetExceeded()):
                report = run(dest,case_slugs=["holdout-nw"],max_seconds=1,progress=lambda _:None)
            self.assertEqual(report["status"],"timed_out_partial")
            self.assertEqual(report["cases_completed"],{})
            self.assertEqual(json.loads((dest/"suite_summary.json").read_text())["first_unfinished_case"],"holdout-nw")

    def test_interrupted_stage_exports_only_cached_positions_and_retains_best(self):
        times = np.arange(0.,100.)
        track = Track("test", times, np.column_stack((75*(times-50), 1000+0*times, 800+0*times)))
        curve = forward_curve(track, (0,0,0))
        t = np.arange(30.,60.)
        obs = 120 * np.interp(t, curve.arrival_s, curve.ratio)
        event = Event((t[0],t[-1]), 52, (110,130,.2), trace_points=np.column_stack((t,obs)).tolist())
        profile = Profile([track],[event],clock_half_s=0)
        points = [(0,0,0), (25,0,0), (50,0,0)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("aircraft_doppler.matching._deadline_check", side_effect=[None,None,BudgetExceeded("limit")]):
                with self.assertRaises(BudgetExceeded):
                    _score_stage(profile, points, root, 25)
            table = pd.read_csv(root/"grid_25m.csv")
            self.assertEqual(table.x_m.tolist(), [0,25])
            self.assertTrue(np.isfinite(table.loss_hz2).all())
            best = _best_fit(profile.cached_table(), 1)
            self.assertEqual(best["xyz_m"], [0,0,0])
            self.assertEqual(best["pair"], "test")
            self.assertAlmostEqual(best["loss_hz2"], 0)

    def test_inference_is_independent_of_truth_file(self):
        from aircraft_doppler.wide_fixture import SCENES, make_scene
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"generated"
            make_scene(path,next(s for s in SCENES if s.slug == "no-flyovers"))
            def deny(*args, **kwargs):
                raise AssertionError("inference cannot read JSON ground truth")
            files = [path/name for name in ("synthetic.wav","tracks.csv","candidates.csv")]
            with patch.object(Path,"read_text",deny):
                result = infer(*files,Path(tmp)/"inference")
            self.assertEqual(result["recording_duration_s"],1620.)
            self.assertEqual(result["status"],"abstained")
            self.assertNotIn("estimated_xyz_m",result)


if __name__ == "__main__":
    unittest.main()
