"""Continuous field fits and attempts to falsify a proposed two-pass fix.

Every estimate uses a shared clock. The wider pitch, timing and sound
speed probes can disqualify the result and never replace it.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .corroboration import ALTERNATIVE_LOSS_RATIO, PITCH_FLOOR_HZ, training_jitter_hz
from .matching import (LOCAL_STEP_S, MAX_SPAN_M, NEAR_BEST_MSE_HZ2, PAIR_MSE_GAP_HZ2,
                       SOUND_MPS, STAGES, TRACE_RMSE_LIMIT_HZ, _clock_losses, _deadline_check)
from .measurement import fit_ideal_trace
from .physics import received_samples

STARTS_PER_ASSIGNMENT = 7
SPLIT_CLOCK_STARTS = 6
MAX_DRIFT_HZ_S = .03
DRIFT_PENALTY_S = 10.
MIN_DRIFT_SPAN_S = 40.
TIMING_SHIFT_M = 150.


def _separated(starts, limit):
    """Keep the best start in each distinct part of the search area."""
    selected = []
    for seed in starts:
        if all(np.hypot(seed[0]-x, seed[1]-y) > MAX_SPAN_M for x, y in selected):
            selected.append(seed[:2])
            yield seed
            if len(selected) == limit:
                break


@dataclass
class _Fit:
    xy: np.ndarray
    clocks: np.ndarray
    sources: list[float]
    losses: list[float]
    cost: float
    sound_mps: float = SOUND_MPS
    slopes: np.ndarray | None = None


class _Pair:
    def __init__(self, profile, indices, identity):
        lookup = {flight[0]: j for j, flight in enumerate(profile.flights)}
        self.profile = profile
        self.keys = [(i, lookup[name]) for i, name in zip(indices, identity.split("|"), strict=True)]

    def _curves(self, xy, c=SOUND_MPS):
        _deadline_check(self.profile.deadline)
        for i, j in self.keys:
            _, _, _, t, p, v = self.profile.flights[j]
            yield i, t, received_samples(t, p-(*xy, 0.), v, c, self.profile.flows[j])

    def solve(self, seed, edge, mode="locked", *, bearing=None):
        """Fit only training observations. Profile each source frequency analytically."""
        profile = self.profile
        center = profile.clock_center
        local = mode == "local"
        separate = mode in ("separate_clocks", "separate_drift")
        mild = mode in ("slow_drift", "separate_drift")
        changing_pitch = mild or mode == "varying_pitch"
        sound_speed = mode == "sound_speed"
        radius = profile.clock_half*(2 if separate else 1)
        clock_count = 2 if separate else 1
        lo = [-edge, -edge]+[center-radius]*clock_count
        hi = [edge, edge]+[center+radius]*clock_count
        if changing_pitch:
            # Only the wider sensitivity test can reach 3.6 Hz/min.
            limit = MAX_DRIFT_HZ_S if mild else .06
            lo.extend([-limit] * 2)
            hi.extend([limit] * 2)
            seed = np.r_[seed, 0., 0.]
        if sound_speed:
            # Test a common effective speed in still air only. A supplied
            # weather profile already specifies a separate speed per path.
            lo.append(-12.)
            hi.append(12.)
            seed = np.r_[seed, 0.]
        step = STAGES[-1][0]
        scale = np.array([step, step, 1.])
        if local:
            lo = np.maximum(seed-scale, lo)
            hi = np.minimum(seed+scale, hi)

        def evaluate(point):
            clocks = np.resize(point[2:2+clock_count], 2)
            errors, sources = [], []
            c = SOUND_MPS+point[-1] if sound_speed else SOUND_MPS
            for k, (i, te, curve) in enumerate(self._curves(point[:2], c)):
                start, end = profile.coverage[i]+clocks[k]
                if curve is None or start < curve[0][0] or end > curve[0][-1]:
                    return None
                t, hz = profile.traces[i].T
                arrival = t+clocks[k]
                q = np.interp(arrival, *curve)
                shift = 0.
                if changing_pitch:
                    # Source frequency changes in emission time.
                    mid = np.interp((start+end)/2, curve[0], te)
                    shift = point[2 + clock_count + k] * (np.interp(arrival, curve[0], te) - mid)
                f0 = np.clip((q @ (hz-q*shift))/(q @ q), *profile.bands[i])
                errors.append((q*(f0+shift)-hz)/np.sqrt(len(q)))
                sources.append(float(f0))
            return errors, sources, clocks

        size = sum(len(profile.traces[i]) for i, _ in self.keys) + 2*changing_pitch + sound_speed

        def residual(point):
            fit = evaluate(point)
            if fit is None:
                return np.full(size, 1.e4)
            errors = fit[0]
            if changing_pitch:
                # A 0.03 Hz/s drift carries a 0.05 Hz RMS penalty per event.
                # For a correction, charge 0.05 Hz for just 0.005 Hz/s.
                weight = DRIFT_PENALTY_S if mild else .05/.03
                errors.append(point[-2:] * weight)
            if sound_speed:
                # A 5 m/s change carries one 0.05 Hz RMS penalty.
                errors.append(point[-1:]*(.05/5))
            return np.concatenate(errors)

        options = dict(x_scale=scale if local else "jac", max_nfev=30 if local else 50)
        if bearing is None:
            solved = least_squares(residual, seed, bounds=(lo, hi), **options)
            point = solved.x
        else:
            # The unconstrained two-clock fits can all return to the
            # original neighborhood. Test the edge of that neighborhood
            # explicitly by fitting a bearing instead of two coordinates.
            def position(values):
                xy = seed[:2] + MAX_SPAN_M/2 * np.array([np.cos(values[0]), np.sin(values[0])])
                return np.r_[xy, values[1:]]

            bounds = (np.r_[-np.inf, lo[2:]], np.r_[np.inf, hi[2:]])
            solved = least_squares(lambda x: residual(position(x)), np.r_[bearing, seed[2:]],
                                   bounds=bounds, **options)
            point = position(solved.x)
            if max(abs(point[:2])) > edge:
                return None
        fit = evaluate(point)
        if not solved.success or fit is None:
            return None
        errors, sources, clocks = fit
        c = float(SOUND_MPS+point[-1]) if sound_speed else SOUND_MPS
        return _Fit(point[:2], clocks, sources, [float(e @ e) for e in errors], float(solved.cost), c,
                    point[-2:] if changing_pitch else None)

    def _clock_survey(self, key, positions):
        """Find each flight's best covered time at each survey point."""
        pr = self.profile
        i, j = key
        _, _, _, t, p, v = pr.flights[j]
        half = pr.clock_half*2
        clocks = np.arange(-half, half+LOCAL_STEP_S/2, LOCAL_STEP_S)+pr.clock_center
        trials = np.full((len(positions), 2), np.inf)
        for row, (x, y, _) in enumerate(positions):
            _deadline_check(pr.deadline)
            curve = received_samples(t, p-(x, y, 0.), v, SOUND_MPS, pr.flows[j])
            if curve is None:
                continue
            lo, hi = curve[0][[0, -1]]-pr.coverage[i]
            valid = clocks[clocks.searchsorted(lo):clocks.searchsorted(hi, side="right")]
            if not len(valid):
                continue
            losses = _clock_losses(curve, pr.traces[i], pr.bands[i], valid, pr.kernels[i])
            k = losses.argmin()
            trials[row] = losses[k], valid[k]
        return trials

    def split_seeds(self, positions, cache=None, limit=SPLIT_CLOCK_STARTS):
        """Search for competing locations without assuming a shared clock."""
        # Flight pairs reuse many of the same trajectories. Score each
        # event and flight just once, then combine their scores by position.
        if cache is None:
            cache = {}
        for key in self.keys:
            if key not in cache:
                cache[key] = self._clock_survey(key, positions)
        first, second = (cache[key] for key in self.keys)
        scores = first[:, 0] + second[:, 0]
        starts = (np.array([*positions[i][:2], first[i, 1], second[i, 1]])
                  for i in np.argsort(scores, kind="stable") if np.isfinite(scores[i]))
        return _separated(starts, limit)

    def held_loss(self, fit, held):
        errors = []
        for k, (i, te, curve) in enumerate(self._curves(fit.xy, fit.sound_mps)):
            t, hz = np.vstack(held[k]).T
            arrival = t + fit.clocks[k]
            source = fit.sources[k]
            if fit.slopes is not None:
                mid = np.interp(self.profile.coverage[i].mean() + fit.clocks[k], curve[0], te)
                source += fit.slopes[k] * (np.interp(arrival, curve[0], te) - mid)
            delta = source * np.interp(arrival, *curve) - hz
            errors.append(np.mean(delta**2))
        return float(np.mean(errors))

    def pitch_residuals(self, fit, held):
        """Look for persistent errors too small for the individual block checks.

        A clean peak can be located much more precisely than one spectral
        bin. Estimate its short-term scatter on training frames separated by
        one Hann window, without interpolating gaps. Use a median across all
        scored frames so a brief interruption cannot dominate this test.
        """
        reports = []
        for k, (i, _, curve) in enumerate(self._curves(fit.xy, fit.sound_mps)):
            train = self.profile.traces[i]
            times, hz = np.vstack([train, *held[k]]).T
            pooled = hz-fit.sources[k]*np.interp(times+fit.clocks[k], *curve)
            t = train[:, 0]
            err = pooled[:len(t)]
            sigma = training_jitter_hz(t, err, 1.)
            limit = max(PITCH_FLOOR_HZ, 2*sigma)
            reports.append({"median_absolute_error_hz": float(np.median(abs(pooled))),
                            "training_jitter_hz": float(sigma), "limit_hz": limit})
        return reports


def _seed(row):
    return row[["x_m", "y_m", "clock_offset_s"]].to_numpy(float)


@dataclass
class _Mode:
    indices: tuple[int, ...]
    identity: str
    xy: np.ndarray
    loss: float


def _survey_seeds(starts):
    """Keep the strongest samples and the best separated survey basins."""
    chosen = list(_separated(starts, 3))
    yield from chosen
    # A course can give several distinct solutions, one on each side
    # of each flight. Adjacent grid points may all converge to one.
    for seed in starts:
        if all(np.hypot(seed[0]-s[0], seed[1]-s[1]) > 2*MAX_SPAN_M for s in chosen):
            yield seed
            chosen.append(seed)
            if len(chosen) >= STARTS_PER_ASSIGNMENT:
                break


def survey_modes(profile, survey, edge):
    """Fit every plausible assignment continuously before comparing lattice scores.

    A different flight pair can fit between samples even when the first
    pair lands exactly on a grid point. Keep separate starts for mirrored
    paths. A failed fit still gets its measured grid neighborhood checked.
    """
    # A narrow minimum can look uncompetitive 250 m away. Give every
    # retained assignment one continuous fit before comparing it with
    # others. Keep the wider set of starts for close competitors.
    viable = survey[(survey.loss_hz2 <= survey.iloc[0].loss_hz2+STAGES[0][3])
                    | ~survey.duplicated(profile.pair_columns)]
    modes = []
    for key, rows in viable.groupby(profile.pair_columns, sort=False):
        identity = key[0]
        indices = tuple(map(int, key[1].split(","))) if len(key) == 2 else profile.event_groups[0]
        pair = _Pair(profile, indices, identity)
        starts = rows[["x_m", "y_m", "clock_offset_s", "loss_hz2"]].to_numpy()
        for start in _survey_seeds(starts):
            fit = pair.solve(start[:3], edge)
            xy, loss = start[:2], start[3]
            if fit is not None:
                refined_loss = float(np.mean(fit.losses))
                if refined_loss < loss:
                    xy, loss = fit.xy, refined_loss
            modes.append(_Mode(indices, identity, xy, loss))
    best = min(mode.loss for mode in modes)
    cutoff = max(TRACE_RMSE_LIMIT_HZ**2, best+STAGES[-1][3])
    step = STAGES[-1][0]
    centers = {(round(m.xy[0]/step)*step, round(m.xy[1]/step)*step, 0)
               for m in modes if m.loss <= cutoff}
    return sorted(centers), modes


def _with_fit(winner, fit):
    refined = winner.copy()
    refined[["x_m", "y_m", "clock_offset_s"]] = [*fit.xy, fit.clocks[0]]
    refined["loss_hz2"] = float(np.mean(fit.losses))
    for k, (loss, source) in enumerate(zip(fit.losses, fit.sources, strict=True), 1):
        refined[f"event_{k}_loss_hz2"] = loss
        refined[f"event_{k}_source_hz"] = source
    return refined


def fit_pair(profile, indices, winner, edge):
    """Remove rounding error within one fine cell, preserving the grid's ambiguity checks."""
    fit = _Pair(profile, indices, winner.flight_pair).solve(_seed(winner), edge, "local")
    return _with_fit(winner, fit) if fit is not None and fit.cost < winner.loss_hz2 else winner


def _sustained_trend(t, hz, te, curve, clock, slope, scatter):
    """Require the same direction of drift in three parts of the training sound."""
    emission = np.interp(t + clock, curve[0], te)
    if abs(slope)*np.std(emission) < 2*scatter:
        return False
    source = hz/np.interp(t + clock, *curve)
    errors = source - slope*(emission - emission.mean())
    clean = abs(errors - np.median(errors)) <= 3*scatter
    for rows in np.array_split(np.arange(len(t)), 3):
        x = rows[clean[rows]]
        if len(x) < 4 or slope * ((emission[x]-emission[x].mean()) @ source[x]) <= 0.:
            return False
    return True


def _drift_supported(pair, winner, fit):
    """Require direct evidence of a trend or of motion beyond a straight flight."""
    jitter, gains = [], []
    direct = False
    changed = list(pair._curves(fit.xy))
    for k, (i, _, curve) in enumerate(pair._curves(_seed(winner)[:2]), 1):
        t, hz = pair.profile.traces[i].T
        prediction = winner[f"event_{k}_source_hz"] * np.interp(t + winner.clock_offset_s, *curve)
        jitter.append(training_jitter_hz(t, hz - prediction, 1.)**2)
        scatter = max(PITCH_FLOOR_HZ, np.sqrt(jitter[-1]))
        loss = winner[f"event_{k}_loss_hz2"]
        _, te, model = changed[k-1]
        if loss-fit.losses[k-1] > 4*scatter**2 and _sustained_trend(
                t, hz, te, model, fit.clocks[k-1], fit.slopes[k-1], scatter):
            direct = True
            continue
        reference = fit_ideal_trace(t, hz, (80., 2000., np.median(hz), np.median(t)))
        if not reference["success"] or reference["rmse_hz"]**2 < ALTERNATIVE_LOSS_RATIO * loss:
            return False
        gains.append(reference["rmse_hz"]**2 - loss)

    noise = max(PITCH_FLOOR_HZ**2, float(np.mean(jitter)))
    return (direct or max(gains) > noise) and winner.loss_hz2 - fit.cost > noise/4


def refine_pitch(profile, indices, winner, held, edge):
    """Lock a small linear change in emitted frequency from training samples only.

    Keep the raw catalogue search, identity and ambiguity tests. The two
    slopes share the original recorder and clock. Neither may move the
    solution beyond half the accepted span.
    """
    if any(np.ptp(profile.traces[i][:, 0]) < MIN_DRIFT_SPAN_S for i in indices):
        return None
    pair = _Pair(profile, indices, winner.flight_pair)
    seed = _seed(winner)
    fit = pair.solve(seed, edge, "slow_drift")
    # A bounded least-squares solution can stop a few ulps inside a limit.
    if fit is None or abs(fit.slopes).max() >= MAX_DRIFT_HZ_S - 1.e-8:
        return None
    shift = float(np.linalg.norm(fit.xy - seed[:2]))
    if shift > MAX_SPAN_M/2 or not _drift_supported(pair, winner, fit):
        return None

    # Apply the locked change to each *measured* frame. Subtracting its
    # received contribution preserves the error in Hz, including on blocks
    # that played no role in choosing the trajectory, clock or slopes.
    traces, blocks = list(profile.traces), list(held)
    for k, (i, te, curve) in enumerate(pair._curves(fit.xy)):
        clock = fit.clocks[k]
        mid = np.interp(profile.coverage[i].mean() + clock, curve[0], te)

        def corrected(values):
            result = values.copy()
            arrival = values[:, 0] + clock
            elapsed = np.interp(arrival, curve[0], te) - mid
            result[:, 1] -= fit.slopes[k] * elapsed * np.interp(arrival, *curve)
            return result

        traces[i] = corrected(traces[i])
        blocks[i] = [corrected(block) for block in blocks[i]]
    audit = {"emitted_slopes_hz_s": fit.slopes.tolist(), "position_shift_m": shift,
             "initial_mse_hz2": float(winner.loss_hz2), "penalized_mse_hz2": fit.cost}
    return _with_fit(winner, fit), traces, blocks, audit


def _competing_clocks(pair, identity, same_audio, edge, positions, cache):
    """Start each competing pair with both shared and independent times.

    An edit can make the right flight look poor with a shared time. Starting
    only there can trap both clocks near an unrelated local minimum.
    """
    indices = tuple(i for i, _ in pair.keys)
    candidates = same_audio.drop_duplicates("flight_pair")
    best = None
    converged = 0
    for row in candidates.itertuples():
        if row.flight_pair == identity:
            continue
        rival = _Pair(pair.profile, indices, row.flight_pair)
        shared = np.array([row.x_m, row.y_m, row.clock_offset_s, row.clock_offset_s])
        starts = [shared, *rival.split_seeds(positions, cache, limit=1)]
        for seed in starts:
            fit = rival.solve(seed, edge, "separate_clocks")
            if fit is None:
                continue
            converged += 1
            if best is None or fit.cost < best[1].cost:
                best = rival, fit
    return best, converged


def _independent_windows(trace):
    """Count measured frames at least one field Hann window apart."""
    count, next_time = 0, -np.inf
    for time in trace[:, 0]:
        if time >= next_time:
            count += 1
            next_time = time + 1.
    return count


def _split_span(pair, converged, fixed, held, original_held, margin):
    """Check whether allowing different clocks makes distant locations plausible."""
    # Mirrored paths can give the same pitch if the two recordings are
    # allowed different clocks. Count that ambiguity only with evidence of
    # a timing error. Tiny numerical gains can reflect the symmetry of
    # straight tracks. Require one pitch-floor error of improvement over
    # the independent training frames or the reserved blocks.
    counts = (_independent_windows(pair.profile.traces[i]) for i, _ in pair.keys)
    train_margin = PITCH_FLOOR_HZ**2 / (2 * min(counts))
    compatible = [fixed.xy]
    timing_supported = False
    for fit in converged:
        train_gap = fit.cost - fixed.cost
        if train_gap > PAIR_MSE_GAP_HZ2:
            continue
        held_gap = pair.held_loss(fit, held) - original_held
        separated = abs(fit.clocks[0] - fit.clocks[1]) > 1.
        better = held_gap < -margin or (separated and train_gap < -train_margin)
        if ((better and train_gap < 0 and held_gap < 0)
                or (separated and held_gap < -margin and train_gap + held_gap < -margin)):
            timing_supported = True
        # Charge one pitch-floor error across the two mean losses, with
        # the ordinary tie limit on each. Never report a split-clock fit.
        if held_gap <= PAIR_MSE_GAP_HZ2 and train_gap + held_gap <= PITCH_FLOOR_HZ**2:
            compatible.append(fit.xy)
    span = max(float(np.linalg.norm(x-y)) for x in compatible for y in compatible)
    return span, timing_supported


def _check_timing_and_pitch(pair, origin, held, starts, edge, timing_supported, drift_used, audit, reasons):
    """Try to explain a location error as both a small pitch trend and a cut."""
    common = pair.solve(origin, edge, "slow_drift")
    if common is None:
        reasons.append("The common-clock pitch check did not converge")
        return
    alternatives = [pair.solve(seed, edge, "separate_drift") for seed in starts]
    fits = [f for f in alternatives if f is not None]
    if not fits:
        reasons.append("The combined timing and pitch check did not converge")
        return

    def distance(fit):
        return float(np.linalg.norm(fit.xy - origin[:2]))

    # Compare the best local explanation with the best rival outside
    # half the acceptable span, and the best one outside the entire span.
    # Pick all three on training cost before predicting any reserved block.
    nearby = [f for f in fits if distance(f) <= MAX_SPAN_M / 2]
    best = min(nearby, key=lambda f: f.cost, default=None)
    separate = [f for f in fits if abs(f.clocks[0] - f.clocks[1]) > 1.]
    rivals = [min((f for f in separate if distance(f) > limit), default=None, key=lambda f: f.cost)
              for limit in (MAX_SPAN_M / 2, MAX_SPAN_M)]
    # Also check a shallow direction with no distinct second minimum.
    limit = np.r_[common.xy, common.clocks]
    boundary = [pair.solve(limit, edge, "separate_drift", bearing=theta) for theta in (0., np.pi)]
    witness = min((f for f in boundary if f is not None), key=lambda f: f.cost, default=None)
    baseline = pair.held_loss(common, held)
    local = pair.held_loss(best, held) if best is not None else None
    counts = [_independent_windows(pair.profile.traces[i]) for i, _ in pair.keys]
    margin = PITCH_FLOOR_HZ**2 / (2*min(counts))
    checks = []
    audit["timing_with_pitch_drift"] = {"converged": len(fits), "rivals": checks}
    if rivals[1] is rivals[0]:
        rivals = rivals[:1]
    block_margin = PITCH_FLOOR_HZ**2 / (2*min(map(len, held)))
    if witness is not None and abs(np.ptp(witness.clocks)) > 1.:
        rivals.append(witness)
    for candidate in rivals:
        if candidate is None:
            continue
        loss = pair.held_loss(candidate, held)
        training_gain = common.cost - candidate.cost
        check_gain = baseline - loss
        local_wins = (best is not None and best.cost <= candidate.cost and local <= loss)
        improves = training_gain > 0 and check_gain > 0 and training_gain + check_gain > margin
        close = (min(training_gain, check_gain) >= -PAIR_MSE_GAP_HZ2
                 and training_gain + check_gain >= -PITCH_FLOOR_HZ**2)
        checks.append({"position_shift_m": distance(candidate),
                       "difference_s": float(abs(candidate.clocks[0] - candidate.clocks[1])),
                       "training_gain_hz2": float(training_gain), "heldout_gain_hz2": float(check_gain),
                       "boundary_probe": candidate is witness,
                       "local_split_preferred": bool(local_wins)})
        # A timing change can move the fit without improving training
        # error. Require a gain on the reserved sound and a training tie.
        if candidate is witness:
            improves = check_gain > margin and training_gain >= -block_margin
        ambiguous = distance(candidate) > MAX_SPAN_M and close
        # A pure mirror can tie with independent clocks. Treat that
        # as a conflict if timing evidence exists or a correction masked it.
        if (improves and not local_wins) or (ambiguous and (timing_supported or (drift_used and not local_wins))):
            reasons.append("Small changes in engine pitch and timing also fit a distant location")
            return


def _check_clocks(pair, identity, same_audio, held, positions, edge, fixed, original_held, audit, reasons, raw):
    # A split clock adds a free parameter. For small training gains, also
    # require a measurable gain on the reserved sound. Use one pitch-floor
    # error over the independent blocks, giving the two passes equal weight.
    blocks = min(map(len, held))
    margin = PITCH_FLOOR_HZ**2 / (2 * blocks)

    def conflict(fit, loss):
        ratio = ALTERNATIVE_LOSS_RATIO
        return ((fit.cost < fixed.cost and loss + margin < original_held)
                or (fit.cost < ratio*fixed.cost and loss*ratio <= original_held))

    cache = {}
    starts = list(pair.split_seeds(positions, cache))
    fits = [pair.solve(seed, edge, "separate_clocks") for seed in starts]
    converged = [fit for fit in fits if fit is not None]
    if not converged or fits[0] is None:
        reasons.append("The separate clock check did not converge")
        return
    # Choose one alternative location and one alternative flight assignment
    # from training data only. They can veto a fix, never replace it.
    distant = [fit for fit in converged if np.linalg.norm(fit.xy-fixed.xy) > MAX_SPAN_M]
    best = min(converged, key=lambda fit: fit.cost)
    split = min(distant, key=lambda fit: fit.cost, default=best)
    separate_held = pair.held_loss(split, held)
    audit["separate_clocks"] = {
        "starts": len(fits), "converged": len(converged), "distant": len(distant),
        "best_training_fit": split is best,
        "difference_s": float(abs(split.clocks[0]-split.clocks[1])),
        "position_shift_m": float(np.linalg.norm(split.xy-fixed.xy)),
        "training_mse_hz2": split.cost, "heldout_mse_hz2": separate_held,
        "shared_clock_heldout_mse_hz2": original_held, "heldout_margin_hz2": margin,
    }
    span, timing_supported = _split_span(pair, converged, fixed, held, original_held, margin)
    audit["separate_clocks"].update(compatible_span_m=span, timing_supported=timing_supported)
    best_held = separate_held if split is best else pair.held_loss(best, held)
    locally_explained = split is not best and best_held <= separate_held
    audit["separate_clocks"]["local_split_preferred"] = bool(locally_explained)
    # Even a small edit can move the best-supported point considerably.
    # Ask for independent improvements on both parts of the recording.
    best_shift = np.linalg.norm(best.xy-fixed.xy)
    noise = [row["training_jitter_hz"]**2 for row in audit["pitch_residuals"]]
    threshold = max(PITCH_FLOOR_HZ**2/2, float(np.mean(noise)) / (2*blocks))
    adjusted = (abs(best.clocks[0]-best.clocks[1]) > 1.
                and fixed.cost-best.cost > threshold
                and original_held-best_held > threshold)
    audit["separate_clocks"].update(best_shift_m=float(best_shift), improves_both=bool(adjusted),
                                    improvement_threshold_hz2=threshold)
    if ((adjusted and best_shift > TIMING_SHIFT_M) or (timing_supported and span > MAX_SPAN_M)
            or (distant and not locally_explained and conflict(split, separate_held))):
        reasons.append("Separate clocks also explain the audio at a distant position. Check for cuts or timing errors")
        return

    raw_pair, raw_held = raw if raw is not None else (pair, held)
    origin = np.r_[fixed.xy, fixed.clocks[0]]
    _check_timing_and_pitch(raw_pair, origin, raw_held, [*starts, np.r_[fixed.xy, fixed.clocks]],
                            edge, timing_supported, raw is not None, audit, reasons)
    if reasons:
        return

    other, count = _competing_clocks(pair, identity, same_audio, edge, positions, cache)
    if other is not None:
        rival, fit = other
        loss = rival.held_loss(fit, held)
        audit["other_flights_separate_clocks"] = {
            "converged": count, "training_mse_hz2": fit.cost, "heldout_mse_hz2": loss,
            "difference_s": float(abs(fit.clocks[0]-fit.clocks[1])),
        }
        close = (fit.cost <= fixed.cost + PAIR_MSE_GAP_HZ2 and loss <= original_held + PAIR_MSE_GAP_HZ2)
        if close or conflict(fit, loss):
            reasons.append("Other flights fit with a different time between passes. Check for cuts or timing errors")


def _check_power_change(pair, fixed, held, baseline, edge, audit, reasons):
    """Could one smooth change of engine speed per pass move the recorder?

    At each pose, fit a base frequency, slow trend and one transition in
    emission time. Only the position, clock and two transition times need
    nonlinear optimization. The transition takes 18 s from 10% to 90%.
    """
    profile = pair.profile
    radius = np.array([.4*np.ptp(profile.traces[i][:, 0]) for i, _ in pair.keys])
    limit = np.r_[edge, edge, profile.clock_half, radius]
    middle = np.array([0., 0., profile.clock_center, 0., 0.])
    size = sum(len(profile.traces[i]) + 2 for i, _ in pair.keys)
    # Charge .05 Hz RMS for a 2.5 Hz step, in addition to the trend cost.
    penalties = np.array([DRIFT_PENALTY_S, .02])

    def evaluate(point, verify=False):
        residuals = []
        clock = point[2]
        for k, (i, te, curve) in enumerate(pair._curves(point[:2])):
            a, b = profile.coverage[i] + clock
            if curve is None or a < curve[0][0] or b > curve[0][-1]:
                return np.full(size, 1.e4)
            mid = np.interp((a+b)/2, curve[0], te)

            def design(t):
                dt = np.interp(t+clock, curve[0], te) - mid
                ratio = np.interp(t+clock, *curve)
                step = ndtr((dt-point[3+k])/7.) - .5
                return np.column_stack([ratio, ratio*dt, ratio*step])

            t, hz = profile.traces[i].T
            x = design(t)
            mat = x.T @ x
            mat[1:, 1:] += np.diag(len(t)*penalties**2)
            source = np.linalg.solve(mat, x.T @ hz)
            source[0] = np.clip(source[0], *profile.bands[i])
            if verify:
                t, hz = np.vstack(held[k]).T
                x = design(t)
            else:
                residuals.append(source[1:]*penalties)
            residuals.append((x @ source - hz)/np.sqrt(len(t)))
        return np.concatenate(residuals)

    # Start in the middle and a fifth of the duration to either side.
    trials = []
    for offset in (0., -.5, .5):
        seed = np.r_[fixed.xy, fixed.clocks[0], radius*offset]
        result = least_squares(evaluate, seed, bounds=(middle-limit, middle+limit),
                               x_scale="jac", max_nfev=60, ftol=1.e-6)
        if result.success and result.cost < 1.e4:
            trials.append(result)
    if not trials:
        reasons.append("The engine power change check did not converge")
        return
    best = min(trials, key=lambda f: f.cost)
    # The reserved frames can only veto the original estimate.
    errors = evaluate(best.x, verify=True)
    loss = float(errors @ errors / 2)
    shift = float(np.linalg.norm(best.x[:2] - fixed.xy))
    variance = [max(PITCH_FLOOR_HZ, row["training_jitter_hz"])**2 for row in audit["pitch_residuals"]]
    margin = float(np.mean(variance)) / (2*min(map(len, held)))
    audit["power_change"] = {"converged": len(trials), "position_shift_m": shift,
                             "training_gain_hz2": float(fixed.cost-best.cost),
                             "heldout_gain_hz2": baseline-loss, "margin_hz2": margin}
    if shift > TIMING_SHIFT_M and min(fixed.cost-best.cost, baseline-loss) > margin:
        reasons.append("Changing engine power explains the pitch better at a different location")


def check_stability(profile, indices, winner, same_audio, held, positions, edge, modes=(), *, original=None):
    """Test whether a stronger, contradictory explanation exists for these very passes."""
    pair = _Pair(profile, indices, winner.flight_pair)
    origin = _seed(winner)
    audit, reasons = {}, []
    fixed = _Fit(origin[:2], np.repeat(origin[2], 2),
                 [winner.event_1_source_hz, winner.event_2_source_hz], [], winner.loss_hz2)
    # Survey fits all used the uncorrected pitch. Compare them at the
    # same stage so a local pitch correction cannot hide a spatial tie.
    survey = original[2] if original is not None else winner
    rivals = [m.loss for m in modes if m.indices == indices and m.identity != winner.flight_pair]
    if rivals:
        gap = float(min(rivals)-survey.loss_hz2)
        audit["survey_alternative_mse_gap_hz2"] = gap
        if gap <= PAIR_MSE_GAP_HZ2:
            reasons.append("Another flight pair explains the same audio between grid points")
    if any(m.indices == indices and m.identity == winner.flight_pair
           and m.loss <= survey.loss_hz2+NEAR_BEST_MSE_HZ2
           and np.linalg.norm(m.xy-_seed(survey)[:2]) > MAX_SPAN_M for m in modes):
        reasons.append("The same flights also fit at a distant location between grid points")
    # An alternative on the opposite side of a flight path may fall between
    # grainy survey points. Try the best *distant* sample with the same tracks
    # and the original shared clock constraint, even outside the fine grid.
    matching = same_audio[same_audio.flight_pair == winner.flight_pair]
    distance = np.hypot(matching.x_m-origin[0], matching.y_m-origin[1])
    remote = matching[distance > MAX_SPAN_M]
    if not remote.empty:
        other = pair.solve(_seed(remote.iloc[0]), edge)
        if other is not None:
            shift = float(np.linalg.norm(other.xy-origin[:2]))
            gap = float(other.cost-winner.loss_hz2)
            audit["distant_start"] = {"position_shift_m": shift, "mse_difference_hz2": gap}
            if shift > MAX_SPAN_M and gap <= NEAR_BEST_MSE_HZ2:
                reasons.append("A distant location explains the same flights on a shared clock")
        else:
            reasons.append("The alternative location check did not converge")
    # A cut or incorrect interval can masquerade as an observer displacement.
    # Fit the two clocks on training frames, then predict the untouched frames.
    audit["pitch_residuals"] = pair.pitch_residuals(fixed, held)
    original_held = pair.held_loss(fixed, held)
    raw = None
    if original is not None:
        unadjusted, reserved, _ = original
        raw = _Pair(unadjusted, indices, winner.flight_pair), [reserved[i] for i in indices]
    _check_clocks(pair, winner.flight_pair, same_audio, held, positions, edge, fixed, original_held, audit, reasons, raw)

    # Do the same aircraft still win after accounting for a modest engine
    # trend or an error in the nominal still-air speed of sound?
    probes = {"varying_pitch": "engine pitch"}
    diagnostic = fixed
    if profile.end_flow is None:
        probes["sound_speed"] = "the speed of sound"
    viable = same_audio[same_audio.loss_hz2 <= TRACE_RMSE_LIMIT_HZ**2].drop_duplicates("flight_pair")
    # Select one challenger using the training scores alone. A reversal
    # on the reserved frames can veto the fix, never promote the runner-up.
    challengers = viable[viable.flight_pair != winner.flight_pair]
    if not challengers.empty:
        runner = challengers.iloc[0]
        candidate = _Pair(profile, indices, runner.flight_pair)
        fitted = candidate.solve(_seed(runner), edge)
        if fitted is None:
            reasons.append("The alternative flight check did not converge")
        else:
            alternate_held = candidate.held_loss(fitted, held)
            audit["alternative_flights"] = {"heldout_mse_hz2": alternate_held,
                                            "selected_heldout_mse_hz2": original_held}
            if (alternate_held < ALTERNATIVE_LOSS_RATIO*original_held
                    and original_held-alternate_held > PAIR_MSE_GAP_HZ2):
                reasons.append("Another flight pair predicts the withheld audio more accurately")
    for mode, label in probes.items():
        locked = pair.solve(origin, edge, mode)
        if locked is None:
            reasons.append(f"The check for changes in {label} did not converge")
            continue
        if mode == "sound_speed":
            diagnostic = locked
        closest = None
        failed = 0
        for _, row in challengers.iterrows():
            candidate = _Pair(profile, indices, row.flight_pair)
            other = candidate.solve(_seed(row), edge, mode)
            if other is None:
                failed += 1
            elif closest is None or other.cost < closest.cost:
                closest = other
        gap = float(closest.cost-locked.cost) if closest is not None else None
        shift = float(np.linalg.norm(locked.xy-origin[:2]))
        audit[mode] = {"changed_flights": gap is not None and gap < 0, "position_shift_m": shift,
                       "alternative_gap_hz2": gap,
                       "assignments_screened": len(viable)-failed, "failed_fits": failed}
        if failed:
            reasons.append(f"A competing flight fit did not converge under changes in {label}")
        if (gap is not None and gap <= PAIR_MSE_GAP_HZ2) or shift > MAX_SPAN_M:
            reasons.append(f"The flight assignment or location is sensitive to changes in {label}")
    # The reported position, clock and source frequencies must themselves
    # predict the peaks. Refitting the speed of sound also moves all three.
    # That stress test can veto a fix, never rescue the reported fit.
    checks = list(audit["pitch_residuals"])
    if diagnostic is not fixed:
        audit["effective_sound_speed_mps"] = diagnostic.sound_mps
        audit["sound_speed_pitch_residuals"] = pair.pitch_residuals(diagnostic, held)
        checks.extend(audit["sound_speed_pitch_residuals"])
    if any(r["median_absolute_error_hz"] > r["limit_hz"] for r in checks):
        reasons.append("A persistent pitch error exceeds the measured short-term scatter")
    if not reasons:
        _check_power_change(pair, fixed, held, original_held, edge, audit, reasons)
    audit["consistent"] = not reasons
    return audit, reasons
