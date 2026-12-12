"""Continuous field fits and attempts to falsify a proposed two-pass fix.

Only a shared clock and constant source frequencies may produce an estimate.
The more permissive fits below can disqualify that estimate, never replace it.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .corroboration import ALTERNATIVE_LOSS_RATIO, PITCH_FLOOR_HZ, training_jitter_hz
from .matching import (LOCAL_STEP_S, MAX_SPAN_M, NEAR_BEST_MSE_HZ2, PAIR_MSE_GAP_HZ2,
                       SOUND_MPS, STAGES, TRACE_RMSE_LIMIT_HZ, _clock_losses, _deadline_check)
from .physics import received_samples

STARTS_PER_ASSIGNMENT = 3
SPLIT_CLOCK_STARTS = 6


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

    def solve(self, seed, edge, mode="locked"):
        """Fit only training observations. Profile each source frequency analytically."""
        profile = self.profile
        center = profile.clock_center
        local = mode == "local"
        separate = mode == "separate_clocks"
        changing_pitch = mode == "varying_pitch"
        sound_speed = mode == "sound_speed"
        radius = profile.clock_half*(2 if separate else 1)
        clock_count = 2 if separate else 1
        lo = [-edge, -edge]+[center-radius]*clock_count
        hi = [edge, edge]+[center+radius]*clock_count
        if changing_pitch:
            # Sensitivity to slow engine changes of up to 3.6 Hz/min.
            lo.extend([-.06]*2)
            hi.extend([.06]*2)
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
                    shift = point[3+k]*(np.interp(arrival, curve[0], te)-mid)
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
                errors.append(point[-2:]*(.05/.03))
            if sound_speed:
                # A 5 m/s change carries one 0.05 Hz RMS penalty.
                errors.append(point[-1:]*(.05/5))
            return np.concatenate(errors)

        solved = least_squares(residual, seed, bounds=(lo, hi), x_scale=scale if local else "jac",
                               max_nfev=30 if local else 50)
        fit = evaluate(solved.x)
        if not solved.success or fit is None:
            return None
        errors, sources, clocks = fit
        c = float(SOUND_MPS+solved.x[-1]) if sound_speed else SOUND_MPS
        return _Fit(solved.x[:2], clocks, sources, [float(e @ e) for e in errors], float(solved.cost), c)

    def split_seeds(self, positions):
        """Find separate geographic minima with independent clocks on the two flights."""
        pr = self.profile
        half = pr.clock_half*2
        clocks = np.arange(-half, half+LOCAL_STEP_S/2, LOCAL_STEP_S)+pr.clock_center
        starts = []
        for x, y, _ in positions:
            score, times = 0., []
            for i, _, curve in self._curves((x, y)):
                if curve is None:
                    break
                # The wider interval is only a test for discontinuous time.
                # Stay within the actual samples of the two selected tracks.
                lo, hi = curve[0][[0, -1]]-pr.coverage[i]
                valid = clocks[clocks.searchsorted(lo):clocks.searchsorted(hi, side="right")]
                if not len(valid):
                    break
                losses = _clock_losses(curve, pr.traces[i], pr.bands[i], valid, pr.kernels[i])
                k = losses.argmin()
                score += losses[k]
                times.append(valid[k])
            else:
                starts.append((score, np.array([x, y, *times])))
        starts.sort(key=lambda item: item[0])
        return _separated((s for _, s in starts), SPLIT_CLOCK_STARTS)

    def held_loss(self, fit, held):
        errors = []
        for k, (_, _, curve) in enumerate(self._curves(fit.xy)):
            t, hz = np.vstack(held[k]).T
            delta = fit.sources[k]*np.interp(t+fit.clocks[k], *curve)-hz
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
        for start in _separated(starts, STARTS_PER_ASSIGNMENT):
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


def fit_pair(profile, indices, winner, edge):
    """Remove rounding error within one fine cell, preserving the grid's ambiguity checks."""
    fit = _Pair(profile, indices, winner.flight_pair).solve(_seed(winner), edge, "local")
    if fit is None or fit.cost >= winner.loss_hz2:
        return winner
    refined = winner.copy()
    refined[["x_m", "y_m", "clock_offset_s"]] = [*fit.xy, fit.clocks[0]]
    refined["loss_hz2"] = fit.cost
    for k, (loss, source) in enumerate(zip(fit.losses, fit.sources, strict=True), 1):
        refined[f"event_{k}_loss_hz2"] = loss
        refined[f"event_{k}_source_hz"] = source
    return refined


def _competing_clocks(pair, identity, same_audio, edge):
    """Try one free-clock fit per retained rival, starting from its best common-clock fit.

    Even a poor shared-clock score is eligible. A cut can make the real
    flight look far worse on that score than an unrelated nearby track.
    """
    indices = tuple(i for i, _ in pair.keys)
    candidates = same_audio.drop_duplicates("flight_pair")
    best = None
    converged = 0
    for row in candidates.itertuples():
        if row.flight_pair == identity:
            continue
        rival = _Pair(pair.profile, indices, row.flight_pair)
        seed = np.array([row.x_m, row.y_m, row.clock_offset_s, row.clock_offset_s])
        fit = rival.solve(seed, edge, "separate_clocks")
        if fit is None:
            continue
        converged += 1
        if best is None or fit.cost < best[1].cost:
            best = rival, fit
    return best, converged


def _check_clocks(pair, identity, same_audio, held, positions, edge, fixed, original_held, audit, reasons):
    # A split clock adds a free parameter. For small training gains, also
    # require a measurable gain on the reserved sound. Use one pitch-floor
    # error over the independent blocks, giving the two passes equal weight.
    margin = PITCH_FLOOR_HZ**2 / (2 * min(map(len, held)))

    def conflict(fit, loss):
        ratio = ALTERNATIVE_LOSS_RATIO
        return ((fit.cost < fixed.cost and loss + margin < original_held)
                or (fit.cost < ratio*fixed.cost and loss*ratio <= original_held))

    fits = [pair.solve(seed, edge, "separate_clocks") for seed in pair.split_seeds(positions)]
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
    # Equal flexibility matters. A distant fit adds no evidence of a
    # different place if a nearby split does better on both sample sets.
    locally_explained = split is not best and pair.held_loss(best, held) <= separate_held
    audit["separate_clocks"]["local_split_preferred"] = bool(locally_explained)
    if distant and not locally_explained and conflict(split, separate_held):
        reasons.append("Separate clocks also explain the audio at a distant position. Check for cuts or timing errors")
        return

    other, count = _competing_clocks(pair, identity, same_audio, edge)
    if other is not None:
        rival, fit = other
        loss = rival.held_loss(fit, held)
        audit["other_flights_separate_clocks"] = {
            "converged": count, "training_mse_hz2": fit.cost, "heldout_mse_hz2": loss,
            "difference_s": float(abs(fit.clocks[0]-fit.clocks[1])),
        }
        if conflict(fit, loss):
            reasons.append("Other flights fit with a different time between passes. Check for cuts or timing errors")


def check_stability(profile, indices, winner, same_audio, held, positions, edge, modes=()):
    """Test whether a stronger, contradictory explanation exists for these very passes."""
    pair = _Pair(profile, indices, winner.flight_pair)
    origin = _seed(winner)
    audit, reasons = {}, []
    fixed = _Fit(origin[:2], np.repeat(origin[2], 2),
                 [winner.event_1_source_hz, winner.event_2_source_hz], [], winner.loss_hz2)
    # Compare unrounded positions too. Rounding a competing minimum to the
    # nearest fine cell can increase its loss beyond the whole tie margin.
    rivals = [m.loss for m in modes if m.indices == indices and m.identity != winner.flight_pair]
    if rivals:
        gap = float(min(rivals)-winner.loss_hz2)
        audit["survey_alternative_mse_gap_hz2"] = gap
        if gap <= PAIR_MSE_GAP_HZ2:
            reasons.append("Another flight pair explains the same audio between grid points")
    if any(m.indices == indices and m.identity == winner.flight_pair
           and m.loss <= winner.loss_hz2+NEAR_BEST_MSE_HZ2
           and np.linalg.norm(m.xy-origin[:2]) > MAX_SPAN_M for m in modes):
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
    original_held = pair.held_loss(fixed, held)
    _check_clocks(pair, winner.flight_pair, same_audio, held, positions, edge, fixed, original_held, audit, reasons)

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
    audit["pitch_residuals"] = pair.pitch_residuals(fixed, held)
    checks = list(audit["pitch_residuals"])
    if diagnostic is not fixed:
        audit["effective_sound_speed_mps"] = diagnostic.sound_mps
        audit["sound_speed_pitch_residuals"] = pair.pitch_residuals(diagnostic, held)
        checks.extend(audit["sound_speed_pitch_residuals"])
    if any(r["median_absolute_error_hz"] > r["limit_hz"] for r in checks):
        reasons.append("A persistent pitch error exceeds the measured short-term scatter")
    audit["consistent"] = not reasons
    return audit, reasons
