"""Audio-only tracking of single tones and families of moving overtones."""
from collections.abc import Iterator

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from .audio import Spectrogram
from .measurement import fit_ideal_trace, ideal_received_frequency


SINGLE_BAND_HZ = (40, 460)
HARMONIC_BAND_HZ = (55, 212)
WINDOWS_S = (64, 96)


def _ridge(evidence, bin_step, frame_step, *, max_fall_hz_s=5.):
    """Viterbi-style maximum-support path with modest slope/continuity cost."""
    n_freq, n_time = evidence.shape
    shifts = range(-round(max_fall_hz_s * frame_step / bin_step), round(1.0 * frame_step / bin_step) + 1)
    # Positive delta means a higher current bin than the previous one.
    scores = evidence[:, 0]
    previous = np.empty((n_time, n_freq), dtype=np.int32)
    for col in range(1, n_time):
        options = np.full((len(shifts), n_freq), -np.inf)
        for i, delta in enumerate(shifts):
            start, end = max(0, delta), min(n_freq, n_freq + delta)
            options[i, start:end] = scores[start-delta:end-delta] - 0.16 * abs(delta)
        idx = np.argmax(options, axis=0)
        previous[col] = np.arange(n_freq) - np.asarray(shifts)[idx]
        scores = options[idx, np.arange(n_freq)] + evidence[:, col]
    result = np.empty(n_time, dtype=int)
    result[-1] = np.argmax(scores)
    for col in range(n_time - 1, 0, -1):
        result[col-1] = previous[col, result[col]]
    return result


def harmonic_peaks(frequencies, db, prominence, centers, radius, penalty=0.):
    """Return each local maximum in units of fundamental Hz and its support."""
    orders = np.arange(1, len(centers)+1)[:, None]
    valid = (centers > radius) & (centers < len(frequencies)-radius-1)
    offsets = np.arange(-radius, radius+1)
    choices = np.clip(centers, radius+1, len(frequencies)-radius-2)[..., None] + offsets
    cols = np.arange(db.shape[1])
    scores = prominence[choices, cols[None, :, None]] - penalty*abs(offsets)
    # A proximity bonus must never favor the shoulder of a peak, which
    # would then fail the local-maximum test and discard the whole frame.
    if penalty:
        columns = cols[:, None]
        power = db[choices, columns]
        scores[(power < db[choices-1, columns]) | (power < db[choices+1, columns])] = -np.inf
    peaks = np.take_along_axis(choices, scores.argmax(axis=2, keepdims=True), axis=2)[..., 0]
    left, top, right = [db[peaks+d, cols] for d in (-1, 0, 1)]
    curvature = left - 2*top + right
    sub = np.divide(.5*(left-right), curvature, out=np.zeros_like(top), where=curvature < -1e-8)
    step = frequencies[1]-frequencies[0]
    pitch = (frequencies[peaks] + step*np.clip(sub, -.5, .5))/orders
    strength = prominence[peaks, cols]
    supported = valid & (strength >= 6) & (top >= left) & (top >= right)
    return pitch, np.where(supported, strength, 0.)


def consensus(pitch, weights, tolerance):
    """Select the best mutually supported group at each frame, without filling gaps."""
    agree = abs(pitch[:, None, :]-pitch[None, :, :]) <= tolerance
    support = np.sum(agree*weights[None, :, :], axis=1)
    best = np.where(weights > 0, support, 0.).argmax(axis=0)
    group = agree[best, :, np.arange(len(best))].T & (weights > 0)
    votes = weights*group
    total = votes.sum(axis=0)
    hz = np.divide((votes*pitch).sum(axis=0), total, out=np.zeros_like(total), where=total > 0)
    return hz, group


def _measure(spec, db, prominence, guide):
    orders = np.arange(1, 6)[:, None]
    centers = np.rint((orders*guide - spec.f[0])/(spec.f[1]-spec.f[0])).astype(int)
    pitch, strength = harmonic_peaks(spec.f, db, prominence, centers, radius=4, penalty=1.5)
    # A higher harmonic resolves the underlying pitch more finely. Downweight
    # marginal peaks so an unrelated quiet tone cannot steer a loud one.
    weights = np.maximum(strength-4, 0)**1.5 * orders**.4
    hz, votes = consensus(pitch, weights, tolerance=.55)
    count = votes.sum(axis=0)
    level = (strength*votes).sum(axis=0)
    good = ((count >= 2) | (level >= 14)) & (abs(hz-guide) < 1.2)
    return hz, good, count, level


def _coherent_trace(t, hz, good, count, level, sound_speed):
    """Discard isolated bursts and large jumps, retaining only measured frames."""
    dt = t[1]-t[0]
    good &= gaussian_filter1d(good.astype(float), 2/dt) > .4
    if good.sum() < 45:
        return None
    y = hz[good]
    if np.median(y[:8])-np.median(y[-8:]) < 12:
        return None
    initial = (80., 2000., np.median(y), np.median(t[good]))
    fit = fit_ideal_trace(t[good], y, initial, sound_speed)
    params = (fit["speed_mps"], fit["slant_cpa_m"], fit["f0_hz"], fit["delayed_cpa_audio_s"])
    good &= abs(hz - ideal_received_frequency(t, *params, sound_speed)) < 2.5
    # Use neighbours only to flag spikes. No smoothed values enter the fit.
    weight = gaussian_filter1d(good.astype(float), .6/dt)
    local = gaussian_filter1d(hz*good, .6/dt)/np.maximum(.0001, weight)
    good &= abs(hz-local) < 1.
    times, y = t[good], hz[good]
    if len(y) < 45 or not times[0] < params[-1] < times[-1]:
        return None
    support = float(len(y)*dt/(np.ptp(times)+dt))
    single = count is None
    agreement = 0. if single else float(np.mean(count[good] >= 2))
    drop = float(np.median(y[:8])-np.median(y[-8:]))
    # A stepped motor tone or two unrelated plateaus can fit a Doppler curve
    # extremely well after trimming. Require evidence through the transition.
    if drop < 12 or np.max(abs(np.diff(y))) > drop/4:
        return None
    if support < (.55 if single else .42) or (not single and agreement < .30):
        return None
    fit = fit_ideal_trace(times, y, params, sound_speed)
    cpa = fit["delayed_cpa_audio_s"]
    if not fit["success"] or fit["rmse_hz"] > (1.6 if single else 2.75) or not times[0]+5 < cpa < times[-1]-5:
        return None
    quality = support*drop/(fit["f0_hz"]*(1+fit["rmse_hz"]))
    quality *= np.sqrt(min(80., np.ptp(times))/64) * min(1.5, np.median(level[good])/20)
    return np.column_stack((times, y)), {
        "method": "single_tone" if single else "harmonics", "supported_fraction": support,
        "harmonic_agreement": agreement,
        "observations": len(y), "drop_hz": drop, "initial_ideal_fit": fit, "audio_quality": float(quality),
    }


def field_traces(spec: Spectrogram, sound_speed: float) -> Iterator[tuple[np.ndarray, dict]]:
    """Find sustained downward sweeps even when different overtones fade in and out."""
    if len(spec.t) < 45:
        return
    dt = float(spec.t[1]-spec.t[0])
    db = 10*np.log10(np.maximum(spec.power, 1e-20))
    # Digital silence, including a muted stereo channel, carries no
    # evidence about the surrounding sound. Keep the original time axis.
    audible = np.max(spec.power, axis=0) > 1e-20
    if not audible.any():
        return
    background = db if audible.all() else db[:, audible]
    temporal = db - np.median(background, axis=1, keepdims=True)
    del background
    temporal -= .85*np.median(temporal, axis=0, keepdims=True)
    prominence = np.clip(np.minimum(db - gaussian_filter1d(db, 9, axis=0), temporal), 0, 26)
    # A motor changing gears can join a genuine sweep to a louder plateau.
    # Ignore a peak that spends >70% of ten seconds in one frequency bin.
    # Include one unpadded Hz on either side and a second for the transition.
    peaks = (prominence >= 9) & (db == maximum_filter1d(db, 3, axis=0))
    occupancy = uniform_filter1d(peaks.astype(float), 2*round(5/dt)+1, axis=1, mode="nearest")
    steady = maximum_filter1d(occupancy > .7, 5, axis=0)
    prominence[maximum_filter1d(steady, 2*round(1/dt)+1, axis=1)] = 0
    del peaks, occupancy, steady
    yield from _single_traces(spec, db, prominence, sound_speed)
    if spec.f[-1] < 800:
        return
    base = np.arange(HARMONIC_BAND_HZ[0], HARMONIC_BAND_HZ[1]+.25, .25)
    bins = np.rint((np.arange(1, 6)[:, None]*base-spec.f[0])/(spec.f[1]-spec.f[0])).astype(int)
    valid = (bins >= 2) & (bins < len(spec.f)-2)
    comb = maximum_filter1d(prominence, 3, axis=0)[np.clip(bins, 0, len(spec.f)-1)]
    comb *= valid[..., None]
    fundamental = np.maximum(0, comb[0]-7)
    comb.sort(axis=0)
    # Let the second overtone carry the most weight. An isolated strong
    # carrier should score below multiple coincident peaks.
    score = np.maximum(0, .4*comb[-1]+comb[-2]+.55*comb[-3]-14) + .35*fundamental
    del comb
    envelope = gaussian_filter1d(score.max(axis=0), 3/dt)
    peaks, _ = find_peaks(envelope, height=7, prominence=2, distance=max(1, round(40/dt)))
    spans = {(0, len(spec.t))} if np.ptp(spec.t) < 180 else set()
    for center in peaks:
        spans.update(_windows(center, len(spec.t), dt))
    for start, stop in sorted(spans):
        sl = slice(start, stop)
        path = _ridge(score[:, sl], .25, dt, max_fall_hz_s=10.)
        guide = gaussian_filter1d(base[path], 1.4)
        measurements = _measure(spec, db[:, sl], prominence[:, sl], guide)
        result = _coherent_trace(spec.t[sl], *measurements, sound_speed)
        if result is not None:
            trace, diag = result
            yield trace, {**diag, "center_audio_s": float((spec.t[start]+spec.t[stop-1])/2),
                          "band_hz": HARMONIC_BAND_HZ, "half_window_s": float((stop-start-1)*dt/2)}


def _windows(center, frames, dt):
    """Shift a clipped window inward so a pass near an edge stays observable."""
    for seconds in WINDOWS_S:
        width = round(seconds/dt)
        start = max(0, min(center-width//2, frames-1-width))
        yield start, min(frames, start+width+1)
        if width >= frames-1:
            break


def _sweep_seeds(prominence, df, dt):
    """Vote for descending lines on *both* sides of a local spectral peak."""
    half = 6  # seconds on each side
    pad = round(half/dt)
    columns = np.arange(pad, prominence.shape[1]-pad, max(1, round(.5/dt)))
    nearby = maximum_filter1d(prominence, 3, axis=0)
    peaks = (prominence >= 9) & (prominence == nearby)
    i, k = np.where(peaks[:, columns])
    if not len(i):
        return
    j = columns[k]
    best = np.zeros(len(i))
    for slope in (.35, .6, 1., 1.5, 2., 3., 4., 6.):
        early, late = np.zeros_like(best), np.zeros_like(best)
        for sec in range(1, half+1):
            shift, step = round(sec*slope/df), round(sec/dt)
            early += nearby[np.minimum(i+shift, len(nearby)-1), j-step]
            late += nearby[np.maximum(i-shift, 0), j+step]
        strength = (early+late-.5*abs(early-late))/(2*half)
        best = np.maximum(best, strength)
    seeds = []
    for ix in np.argsort(-best, kind="stable"):
        if best[ix] < 9:
            break
        if any(abs(j[ix]-col)*dt < 30 and abs(i[ix]-row)*df < 150 for row, col in seeds):
            continue
        seeds.append((i[ix], j[ix]))
        yield i[ix], j[ix]


def _single_traces(spec, db, prominence, sound_speed):
    """Anchor the path to a measured moving line, even beside a louder hum."""
    dt, df = spec.t[1]-spec.t[0], spec.f[1]-spec.f[0]
    band = (spec.f >= SINGLE_BAND_HZ[0]) & (spec.f < SINGLE_BAND_HZ[1])
    f, db, prominence = spec.f[band], db[band], prominence[band]
    if len(f) < 8:
        return
    for row, center in _sweep_seeds(prominence, df, dt):
        spans = list(_windows(center, len(spec.t), dt))
        # A bright part of an approach may be far from closest passage.
        # Try earlier and later short windows only if the usual pair fails.
        normal = len(spans)
        width = round(WINDOWS_S[0]/dt)
        if width < len(spec.t):
            for offset in (width//8, width-width//8):
                left = max(0, min(center-offset, len(spec.t)-1-width))
                alt = left, left+width+1
                if alt not in spans:
                    spans.append(alt)
        found = False
        for j, (start, stop) in enumerate(spans):
            if found and j >= normal:
                break
            sl = slice(start, stop)
            evidence = np.maximum(0, prominence[:, sl]-6)
            # Force the path to contain the seed. Its reward exceeds the
            # largest possible sum of evidence along any alternative path.
            evidence[row, center-start] += 27*(stop-start)
            path = _ridge(evidence, df, dt, max_fall_hz_s=10.)
            pitch, level = harmonic_peaks(f, db[:, sl], prominence[:, sl], path[None, :], 2, penalty=1.5)
            result = _coherent_trace(spec.t[sl], pitch[0], level[0] >= 8, None, level[0], sound_speed)
            if result is None:
                continue
            trace, diag = result
            if trace[0, 0] < spec.t[center] < trace[-1, 0]:
                found = True
                yield trace, {**diag, "center_audio_s": float(spec.t[center]), "seed_hz": float(f[row]),
                              "band_hz": SINGLE_BAND_HZ, "half_window_s": float((stop-start-1)*dt/2)}
