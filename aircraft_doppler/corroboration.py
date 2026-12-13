"""Guarded temporal validation of locked track/location/clock hypotheses."""
import numpy as np
from .measurement import fit_changing_speed, fit_ideal_trace, ideal_received_frequency
from .physics import forward_curve

PERIOD_S = 16.0
BLOCK_LO_S = 6.0
BLOCK_HI_S = 10.0
GUARD_S = 2.0    # Match the audio Hann window; no overlapping train/validation STFT windows.
MIN_BLOCK_OBSERVATIONS = 5
MIN_HELDOUT_BLOCKS = 3
MIN_TRAIN_OBSERVATIONS = 32
MAX_NOISE_MULTIPLIER = 3.0
MAX_SHAPE_RMSE_RATIO = 2.0
MIN_PASS_FRACTION = .75
BIN_FLOOR_FRACTION = .125
PITCH_FLOOR_HZ = 1/16
ALTERNATIVE_LOSS_RATIO = .8
SETTINGS = {"period_s": PERIOD_S, "holdout_phase_s":[BLOCK_LO_S,BLOCK_HI_S],
            "guard_s":GUARD_S, "min_measured_frames_per_block":MIN_BLOCK_OBSERVATIONS,
            "min_heldout_blocks":MIN_HELDOUT_BLOCKS, "minimum_train_observations":MIN_TRAIN_OBSERVATIONS,
            "max_error_to_local_jitter":MAX_NOISE_MULTIPLIER,"minimum_passing_fraction":MIN_PASS_FRACTION,
            "stft_bin_floor_fraction":BIN_FLOOR_FRACTION}


def split_trace(values, *, field=False):
    """Disjoint fit/verification samples with a one-full-Hann-window guard."""
    trace = np.asarray(values,dtype=float)
    elapsed = trace[:,0] - trace[0,0]
    if field and elapsed[-1] < MIN_HELDOUT_BLOCKS*PERIOD_S:
        # For short passes, reserve a four-second block in each third
        # of the observed frames. Use times only, before any matching.
        # One second keeps even the closest fit and check Hann windows
        # disjoint. Require well-separated centers even on broken traces.
        centers = np.quantile(elapsed, [1/6, 1/2, 5/6])
        if np.min(np.diff(centers)) < 8.:
            return trace, []
        distances = np.abs(elapsed-centers[:, None])
        train = trace[distances.min(axis=0) >= 3.]
        held = [trace[d <= 2.] for d in distances]
        return train, [block for block in held if len(block) >= MIN_BLOCK_OBSERVATIONS]
    phase = np.remainder(elapsed, PERIOD_S)
    train_mask = ((phase <= BLOCK_LO_S-GUARD_S) | (phase >= BLOCK_HI_S+GUARD_S))
    use = ((phase >= BLOCK_LO_S) & (phase <= BLOCK_HI_S))
    ids = np.floor(elapsed / PERIOD_S).astype(int)
    held = [trace[use & (ids == i)] for i in np.unique(ids[use])]
    return trace[train_mask], [block for block in held if len(block) >= MIN_BLOCK_OBSERVATIONS]


def local_jitter_hz(block, bin_spacing, *, window_s=None):
    """Estimate high-frequency ridge scatter, not smooth curvature or bias.

    Standard deviation of [1,-2,1] differences for independent errors is
    sqrt(6)*sigma. Overlapping STFT windows correlate samples, so this is a
    noise proxy, not a statistical standard error. Keep a sub-bin floor.
    """
    if window_s is not None:
        # The .25 s field hop produces highly correlated frames. Estimate
        # scatter from equally spaced triples whose Hann windows do not
        # overlap. Each value is an actual peak, never an interpolated gap.
        t = block[:, 0]-block[0, 0]
        left, middle = np.where(t[None, :]-t[:, None] >= window_s-1.e-7)
        end = 2*t[middle]-t[left]
        right = np.searchsorted(t, end-1.e-7).clip(max=len(t)-1)
        valid = np.abs(t[right]-end) < 1.e-7
        differences = (block[left, 1]-2*block[middle, 1]+block[right, 1])[valid]
    else:  # Reproduce the frozen two-second benchmark profile.
        dt = np.diff(block[:,0])
        adjacent = np.isclose(dt[:-1], dt[1:], rtol=1e-6,atol=1e-5) & (dt[:-1] <= .55)
        differences = np.diff(block[:,1],n=2)[adjacent]
    jitter = 0.
    if len(differences) >= 3:
        jitter = 1.4826*np.median(abs(differences-np.median(differences)))/np.sqrt(6)
    return max(float(bin_spacing*BIN_FLOOR_FRACTION),float(jitter))


def training_jitter_hz(times, residuals, window_s):
    """Robust short-term scatter from measured training peaks one Hann window apart."""
    lag = np.searchsorted(times, times+window_s-1.e-7).clip(max=len(times)-1)
    valid = np.abs(times[lag]-times-window_s) < 1.e-7
    diff = (residuals[lag]-residuals)[valid]
    if len(diff) < 3:
        return 0.
    return float(1.4826*np.median(abs(diff-np.median(diff)))/np.sqrt(2))


def _biased_blocks(details):
    """Look for reserved sections where a less convincing track misses consistently."""
    model = details["training_rmse_hz"]**2
    free = details["audio_only_rmse_hz"]**2
    scatter = max(PITCH_FLOOR_HZ, details["training_jitter_hz"])
    if model <= scatter**2 or free >= ALTERNATIVE_LOSS_RATIO * model:
        return False
    # Training already favors the simple path. Independent sections must
    # agree in pitch, even when large errors of opposite signs average out.
    blocks = details["blocks"]
    limit = 2 * scatter
    passed = sum(abs(b["signed_median_error_hz"]) <= limit for b in blocks)
    details["signed_bias_limit_hz"] = limit
    details["fraction_within_bias_limit"] = passed / len(blocks)
    return details["fraction_within_bias_limit"] < MIN_PASS_FRACTION


def _free_path_better(details, reference, training, blocks, sound_speed, residuals):
    """Challenge a track against a straight flight fitted without the catalogue."""
    t, hz = np.vstack(blocks).T
    predicted = ideal_received_frequency(
        t, reference["speed_mps"], reference["slant_cpa_m"], reference["f0_hz"],
        reference["delayed_cpa_audio_s"], sound_speed)
    simple = np.array([reference["rmse_hz"]**2, np.mean((hz-predicted)**2)])
    actual = np.square([details["training_rmse_hz"], details["heldout_rmse_hz"]])
    # Require a substantial gain in both splits. Weight the two tests
    # equally and allow for the scatter in two noisy pitch measurements.
    margin = max(PITCH_FLOOR_HZ**2 / 2., 2*details["training_jitter_hz"]**2)
    gain = float(np.mean(actual-simple))
    details.update(audio_only_heldout_rmse_hz=float(np.sqrt(simple[1])),
                   audio_only_gain_hz2=gain, audio_only_margin_hz2=margin)
    if gain > margin and np.all(simple < ALTERNATIVE_LOSS_RATIO*actual):
        return True

    # Fit acceleration robustly at the measured training scatter.
    # A candidate never gets credit for fitting held data.
    resolution = max(PITCH_FLOOR_HZ**2, details["training_jitter_hz"]**2)
    if np.mean(actual) <= resolution:
        return False
    alternative = fit_changing_speed(training, np.r_[training[:, 0], t], reference,
                                      sound_speed, scale_hz=np.sqrt(resolution))
    if alternative is None:
        return False
    change, fitted, all_predictions = alternative
    train_prediction, prediction = np.split(all_predictions, [len(training)])
    reserved = float(np.mean((hz-prediction)**2))
    details["changing_speed"] = {"acceleration_mps2": change, "training_mse_hz2": fitted,
                                 "heldout_mse_hz2": reserved}
    changing = np.array([fitted, reserved])

    # A few bad peaks can mask a mismatch over the rest of the pass.
    # Repeat the comparison with each error capped at three jitter scales.
    def bounded(errors):
        return np.array([np.minimum(np.square(e), MAX_NOISE_MULTIPLIER**2 * resolution).mean() for e in errors])

    clipped = bounded(residuals)
    limited = bounded((training[:, 1] - train_prediction, hz - prediction))
    gains = clipped - limited
    details["changing_speed"]["bounded_gain_hz2"] = gains.tolist()
    # Capping makes this comparison sensitive to small, persistent
    # mismatches. Above the resolution floor, budget the extra scatter
    # of both measurements, as in the straight-path comparison.
    extra = resolution - PITCH_FLOOR_HZ**2
    threshold = max(.5 * resolution, 2 * extra)
    if reserved < actual[1] and gains.mean() > threshold and np.all(gains > .25*resolution):
        return True
    if np.mean(actual-changing) > resolution and np.all(2*changing < actual):
        return True
    return (fitted < ALTERNATIVE_LOSS_RATIO * actual[0] and 2*reserved < actual[1]
            and actual[1] - reserved > margin)


def check_locked_hypothesis(winner, tracks, train, held, sound_speed, bin_spacing, *,
                            atmosphere=None, window_s=None, max_rmse_hz=None):
    """Never refit the clock/location/frequencies against withheld samples."""
    pair = winner.flight_pair.split("|")
    if len(pair) != len(train) or len(pair) != len(held):
        raise ValueError("Expected one training trace and one set of withheld blocks per event")
    table = {track.flight_id:track for track in tracks}
    pos = winner[["x_m","y_m","z_m"]].to_numpy(float)
    clock = float(winner.clock_offset_s)
    reports = []
    reasons = []
    limits = np.broadcast_to(max_rmse_hz, len(pair))
    for i, (track_id, training, blocks, pitch_limit) in enumerate(zip(pair, train, held, limits, strict=True), 1):
        details = {"event":i,"fitted_observations":len(training),"blocks":[]}
        if pitch_limit is not None:
            details["pitch_error_limit_hz"] = float(pitch_limit)
        reports.append(details)
        if len(training) < MIN_TRAIN_OBSERVATIONS or len(blocks) < MIN_HELDOUT_BLOCKS:
            reasons.append(f"Event {i} lacks enough guarded corroboration blocks")
            continue
        curve = forward_curve(table[track_id],pos,sound_speed,step_s=.25,atmosphere=atmosphere)
        f0 = float(winner[f"event_{i}_source_hz"])
        scale = None
        if window_s is not None:
            # A smooth pitch can be resolved much more accurately than a bin.
            # Veto a physical match that is substantially worse than a simple
            # straight flight fitted to the same training frames, with no
            # reference to the archive or to any of the verification blocks.
            t, hz = training.T
            reference = fit_ideal_trace(t, hz, (80., 2000., np.median(hz), np.median(t)), sound_speed)
            predicted = f0*np.interp(t+clock, curve.arrival_s, curve.ratio)
            fit_error = float(np.sqrt(np.mean((hz-predicted)**2)))
            # Fix one tolerance per pass before predicting any held block.
            # A short burst inside that block cannot raise its own threshold.
            scatter = training_jitter_hz(t, hz-predicted, window_s)
            scale = max(bin_spacing*BIN_FLOOR_FRACTION, scatter)
            details["training_jitter_hz"] = scatter
            # Allow twice the free fit's RMS error, plus a separate sub-bin
            # resolution floor in quadrature. This is a model check, not a CI.
            limit = float(np.hypot(bin_spacing*BIN_FLOOR_FRACTION,
                                   MAX_SHAPE_RMSE_RATIO*reference["rmse_hz"]))
            details.update(training_rmse_hz=fit_error, audio_only_rmse_hz=reference["rmse_hz"],
                           shape_error_limit_hz=limit)
            if not reference["success"] or fit_error > limit:
                reasons.append(f"Event {i} does not explain the measured pitch as closely as its audio-only fit")
        errors = []
        for block in blocks:
            ts = block[:,0]+clock
            covered = bool(ts[0] >= curve.arrival_s[0] and ts[-1] <= curve.arrival_s[-1])
            row = {"audio_interval_s":[float(block[0,0]),float(block[-1,0])],
                   "observations":len(block),"covered":covered,"passes":False}
            if covered:
                ratio = np.interp(ts,curve.arrival_s,curve.ratio)
                delta = block[:,1]-f0*ratio
                errors.extend(delta)
                noise = scale if scale is not None else local_jitter_hz(block, bin_spacing)
                residual = float(np.median(abs(delta)))
                passes = residual/noise <= MAX_NOISE_MULTIPLIER
                if pitch_limit is not None:
                    passes &= residual <= pitch_limit
                row.update({"median_absolute_error_hz":residual,"local_jitter_floor_hz":noise,
                            "signed_median_error_hz":float(np.median(delta)),
                            "error_to_jitter":residual/noise,"passes":bool(passes)})
            details["blocks"].append(row)
        fraction = sum(row["passes"] for row in details["blocks"])/len(blocks)
        details["passing_fraction"] = fraction
        if pitch_limit is not None:
            if not all(row["covered"] for row in details["blocks"]):
                reasons.append(f"Event {i} lacks track coverage for all withheld blocks")
            elif errors:
                details["heldout_rmse_hz"] = float(np.sqrt(np.mean(np.square(errors))))
                if details["heldout_rmse_hz"] > pitch_limit:
                    reasons.append(f"Event {i} exceeds the absolute RMSE limit on withheld audio")
                if window_s is not None and _biased_blocks(details):
                    reasons.append(f"Event {i} has a weaker audio fit and sustained errors on withheld blocks")
                if window_s is not None and _free_path_better(
                        details, reference, training, blocks, sound_speed, (hz-predicted, errors)):
                    reasons.append(f"Event {i} fits a free path better on both fitted and withheld audio")
        if fraction < MIN_PASS_FRACTION:
            reasons.append(f"Event {i} failed locked predictions on withheld audio ({fraction:.0%} blocks passed)")
    return reports,reasons
