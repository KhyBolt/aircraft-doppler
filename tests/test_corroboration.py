import unittest

import numpy as np
import pandas as pd
from aircraft_doppler.corroboration import split_trace, local_jitter_hz, check_locked_hypothesis
from aircraft_doppler.physics import Track, forward_curve
from aircraft_doppler.matching import _trace_loss


class GuardedCorroborationTests(unittest.TestCase):
    def test_short_sweeps_have_three_separate_blocks_selected_without_pitch(self):
        t = np.arange(0., 36., .25)
        t = t[(t < 23.) | (t > 29.)]
        trace = np.column_stack((t, 129.-t))
        self.assertLess(len(split_trace(trace)[1]), 3)
        train, blocks = split_trace(trace, field=True)
        self.assertEqual(len(blocks), 3)
        self.assertGreaterEqual(len(train), 32)
        for block in blocks:
            self.assertGreaterEqual(len(block), 5)
            self.assertGreaterEqual(abs(block[:, 0, None]-train[:, 0]).min(), 1.)
        arbitrary = np.column_stack((t+1477.242, np.cos(t)))
        shifted, _ = split_trace(arbitrary, field=True)
        np.testing.assert_allclose(shifted[:, 0]-1477.242, train[:, 0])
        # Too short to hold independent windows or too sparse to fit.
        for q in (trace[:50], trace[::5]):
            train, blocks = split_trace(q, field=True)
            self.assertTrue(len(blocks) < 3 or len(train) < 32)

    def test_local_pitch_bias_requires_a_weaker_fit_and_repeated_errors(self):
        from aircraft_doppler.corroboration import _biased_blocks

        report = {"training_rmse_hz": .2, "audio_only_rmse_hz": .14, "training_jitter_hz": .08,
                  "blocks": [{"signed_median_error_hz": e} for e in [.19, .03, -.02, -.01]]}
        self.assertFalse(_biased_blocks(report))
        report["blocks"][-1]["signed_median_error_hz"] = -.2
        self.assertTrue(_biased_blocks(report))
        self.assertEqual(report["fraction_within_bias_limit"], .5)
        report["audio_only_rmse_hz"] = .19
        self.assertFalse(_biased_blocks(report))

    def test_field_scatter_uses_measured_nonoverlapping_samples(self):
        t = np.arange(0, 4.01, .25)
        block = np.column_stack((t, 118.-2*t))
        self.assertEqual(local_jitter_hz(block, 1., window_s=1.), .125)
        # A smoother that correlates adjacent frames can make their second
        # differences tiny. The field estimate samples at least a second apart.
        block[:, 1] += .7*np.sin(2*np.pi*t/3.)
        self.assertGreater(local_jitter_hz(block, 1., window_s=1.), .4)
        self.assertEqual(local_jitter_hz(block[:6], 1., window_s=1.), .125)

    def test_each_flight_uses_its_training_pitch_on_reserved_audio(self):
        from aircraft_doppler.wide import _pass_limits, _within_pair_limit

        # The same error matters twice as much at 80 Hz as at 160 Hz.
        t = np.arange(-60., 61., 2.)
        xyz = np.column_stack((85*t, 1600.+0*t, 1100.+0*t))
        tracks = [Track("low", t, xyz), Track("high", t, xyz)]
        curve = forward_curve(tracks[0], (0., 0., 0.))
        frames = np.arange(-35., 40., .25)
        ratio = np.interp(frames, curve.arrival_s, curve.ratio)
        pitches = [80., 160.]
        train, held = zip(*(split_trace(np.column_stack((frames, f*ratio)), field=True)
                            for f in pitches))
        for blocks in held:
            for block in blocks:
                block[:, 1] += .75
        win = pd.Series(dict(x_m=0., y_m=0., z_m=0., flight_pair="low|high", clock_offset_s=0.,
                             event_1_source_hz=80., event_2_source_hz=160.))
        limits = _pass_limits(pitches)
        np.testing.assert_allclose(limits, [.68, np.sqrt(2.)*.85])
        reports, reasons = check_locked_hypothesis(
            win, tracks, train, held, 343., 1., window_s=1., max_rmse_hz=limits)
        self.assertEqual([r["pitch_error_limit_hz"] for r in reports], list(limits))
        self.assertTrue(any("Event 1 exceeds" in reason for reason in reasons))
        self.assertFalse(any("Event 2 exceeds" in reason for reason in reasons))
        self.assertTrue(_within_pair_limit([.5, 1.]))
        self.assertFalse(_within_pair_limit([.9, .9]))

    def test_verification_noise_cannot_set_its_own_tolerance(self):
        t = np.arange(-60., 61., 2.)
        track = Track("a", t, np.column_stack((85*t, 1600.+0*t, 1100.+0*t)))
        curve = forward_curve(track, (0., 0., 0.))
        frames = np.arange(-35., 40., .25)
        pitch = 120.*np.interp(frames, curve.arrival_s, curve.ratio)
        training, blocks = split_trace(np.column_stack((frames, pitch)), field=True)
        win = pd.Series(dict(x_m=0., y_m=0., z_m=0., flight_pair="a", clock_offset_s=0.,
                             event_1_source_hz=120.))
        rng = np.random.default_rng(29)
        for block in blocks:
            block[:, 1] += rng.choice([-.6, .6], size=len(block))
        report, reasons = check_locked_hypothesis(
            win, [track], [training], [blocks], 343., 1., window_s=1., max_rmse_hz=.85)
        self.assertTrue(any("locked predictions" in msg for msg in reasons))
        self.assertEqual(report[0]["passing_fraction"], 0.)
        for row in report[0]["blocks"]:
            self.assertAlmostEqual(row["local_jitter_floor_hz"], .125)

    def test_clean_tone_rejects_systematic_bias_even_inside_noise_floor(self):
        t = np.arange(-60., 61., 2.)
        tr = Track("a", t, np.column_stack((85*t, 1600.+0*t, 1100.+0*t)))
        curve = forward_curve(tr, (0., 0., 0.))
        frames = np.arange(-35., 40., .25)
        pitch = np.interp(frames, curve.arrival_s, curve.ratio)*120
        training, blocks = split_trace(np.column_stack((frames, pitch)))
        win = pd.Series(dict(x_m=0., y_m=0., z_m=0., flight_pair="a", clock_offset_s=0.,
                             event_1_source_hz=120.25))
        report, reasons = check_locked_hypothesis(
            win, [tr], [training], [blocks], 343., 1., window_s=1., max_rmse_hz=.85)
        self.assertEqual(report[0]["passing_fraction"], 1.)
        self.assertTrue(any("audio-only" in msg for msg in reasons))

    def test_sub_bin_disagreement_must_persist_on_unseen_frames(self):
        t = np.arange(-60., 61., 2.)
        track = Track("a", t, np.column_stack((85*t, 1600.+0*t, 1100.+0*t)))
        curve = forward_curve(track, (0., 0., 0.))
        frames = np.arange(-35., 40., .25)
        trace = np.column_stack((frames, np.interp(frames, curve.arrival_s, curve.ratio)*120))
        train, blocks = split_trace(trace, field=True)
        win = pd.Series(dict(x_m=0., y_m=0., z_m=0., flight_pair="a", clock_offset_s=0.,
                             event_1_source_hz=120.10))

        def check():
            return check_locked_hypothesis(
                win, [track], [train], [blocks], 343., 1., window_s=1., max_rmse_hz=.85)

        report, reasons = check()
        self.assertEqual(len(reasons), 1)
        self.assertIn("free path", reasons[0])
        self.assertLess(report[0]["audio_only_heldout_rmse_hz"], .01)
        # Make the held blocks agree with the physical path instead. The
        # independent audio-only curve must remain locked to the training tone.
        for block in blocks:
            block[:, 1] *= 120.10/120
        report, reasons = check()
        self.assertFalse(reasons)
        self.assertGreater(report[0]["audio_only_heldout_rmse_hz"], .08)
        self.assertLess(report[0]["heldout_rmse_hz"], 1.e-8)

    def test_noisy_blocks_do_not_make_an_arbitrary_match_pass(self):
        t = np.arange(-60., 61., 2.)
        tr = Track("a", t, np.column_stack((85*t, 1600.+0*t, 1100.+0*t)))
        curve = forward_curve(tr, (0., 0., 0.))
        frames = np.arange(-35., 40., .25)
        training, blocks = split_trace(np.column_stack(
            (frames, np.interp(frames, curve.arrival_s, curve.ratio)*120)))
        rng = np.random.default_rng(12008)
        for block in blocks:
            block[:, 1] += rng.normal(0, 2., len(block))
        win = pd.Series(dict(x_m=0., y_m=0., z_m=0., flight_pair="a", clock_offset_s=0.,
                             event_1_source_hz=120.))
        report, reasons = check_locked_hypothesis(
            win, [tr], [training], [blocks], 343., 1., window_s=1., max_rmse_hz=.85)
        self.assertGreater(report[0]["heldout_rmse_hz"], .85)
        self.assertTrue(any("absolute RMSE" in msg for msg in reasons))

    def test_full_hann_guard_and_block_counts(self):
        t = 173.25 + np.arange(128)/2
        train, blocks = split_trace(np.column_stack((t, 100+.01*t)))
        self.assertEqual(len(blocks),4)
        self.assertGreaterEqual(len(train),32)
        for block in blocks:
            self.assertGreaterEqual(np.min(abs(train[:,0,None]-block[None,:,0])),2)
        self.assertAlmostEqual(local_jitter_hz(blocks[0],.5),.0625)

    def test_scoring_must_cover_full_window_not_only_fit_subset(self):
        t = np.arange(1.,11.)
        q = 1.-.002*t
        obs = np.column_stack((t[2:-2], (120*q)[2:-2]))
        curve = (t[1:-1],q[1:-1])
        self.assertAlmostEqual(_trace_loss(curve,obs,(80,160),np.array([0.]))[0][0],0.)
        self.assertTrue(np.isinf(_trace_loss(curve,obs,(80,160),np.array([0.]),(t[0],t[-1]))[0][0]))

    def test_fixed_hypothesis_on_guards_rejects_one_wrong_event_without_refit(self):
        def synthetic_track(label,epoch,offset):
            times = epoch + np.arange(0.,183.,2.)
            pos = np.column_stack([100*(times-epoch-90.), 800.+0*times, 1400.+0*times])
            return Track(label,times,pos+offset)
        track_a = synthetic_track("a",0.,np.array([0.,0.,0.]))
        track_b = synthetic_track("b",640.,np.array([0.,200.,200.]))
        y = [0.,0.,0.]
        clock = 15.
        tracks = [track_a,track_b]
        sources = [114.,103.]
        traces=[]
        for track, f0 in zip(tracks,sources):
            curve = forward_curve(track,y)
            ts = curve.arrival_s[0]+40+np.arange(128)/2
            traces.append(np.column_stack((ts-clock,np.interp(ts,curve.arrival_s,curve.ratio)*f0)))
        train, held = zip(*(split_trace(t) for t in traces))
        win = pd.Series(dict(x_m=0.,y_m=0.,z_m=0.,flight_pair="a|b",clock_offset_s=clock,
                             event_1_source_hz=sources[0],event_2_source_hz=sources[1]))
        _, reasons = check_locked_hypothesis(win, tracks, train, held, 343., .5)
        self.assertFalse(reasons)
        with self.assertRaisesRegex(ValueError, "per event"):
            check_locked_hypothesis(win, tracks, train, held[:1], 343., .5)
        for block in held[1]:
            block[:,1] += .7
        diagnostics,reasons = check_locked_hypothesis(win, tracks, train, held, 343., .5)
        self.assertEqual([a["passing_fraction"] for a in diagnostics],[1.,0.])
        self.assertEqual(len(reasons),1)
        self.assertTrue(reasons[0].startswith("Event 2"))


if __name__ == "__main__":
    unittest.main()
