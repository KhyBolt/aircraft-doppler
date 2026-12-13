"""Audio-only pitch tracking. No candidate positions or flight times enter discovery."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.signal import find_peaks
from .corroboration import MIN_HELDOUT_BLOCKS, MIN_TRAIN_OBSERVATIONS, split_trace
from .harmonics import WINDOWS_S, _ridge, field_traces
from .measurement import fit_ideal_trace
from .search import Event


class InsufficientEvidence(ValueError):
    """The benchmark cannot justify a point estimate."""


def _detect_two_events(spec, sound_speed_mps=343.0, *, reject_bad_candidates=False):
    """Recover two supported tone ridges and rough CPAs from this fixture class.

    Fixed assumptions are benchmark-wide: two isolated, descending tones within
    65–195 Hz, visible for roughly 40 s, separated by at least 55 s. These
    assumptions must not be mistaken for universal detector parameters.
    """
    f, audio_db, evidence, dt, peaks = _find_tonal_peaks(spec, 65, 195)
    if len(peaks) != 2 and not reject_bad_candidates:
        raise InsufficientEvidence(f"Expected two isolated supported tones; detected {len(peaks)}")
    events, diagnostics, rejected = [], [], []
    for peak in peaks:
        try:
            event, diag = _characterize_peak(spec, audio_db, evidence, f, dt, peak, sound_speed_mps,
                                             half_window_s=32 if reject_bad_candidates else 24)
        except InsufficientEvidence as error:
            if not reject_bad_candidates:
                raise
            rejected.append({"tonal_peak_audio_s": float(spec.t[peak]), "reason": str(error)})
            continue
        events.append(event)
        diagnostics.append(diag)
    if len(events) != 2:
        error = InsufficientEvidence(f"Expected two supported descending tones; {len(events)} passed among {len(peaks)} peaks")
        error.audit = {"accepted": diagnostics, "rejected": rejected, "raw_peak_count": int(len(peaks))}
        raise error
    return events, diagnostics, {"rejected": rejected, "raw_peak_count": int(len(peaks))}


def _find_tonal_peaks(spec, low_hz, high_hz):
    freq_mask = (spec.f >= low_hz) & (spec.f <= high_hz)
    f = spec.f[freq_mask]
    if len(f) < 4 or len(spec.t) < 4:
        raise InsufficientEvidence("Not enough spectrogram coverage for the benchmark profile")
    audio_db = 10 * np.log10(np.maximum(spec.power[freq_mask], 1e-20))
    # Persistent tones get suppressed by per-bin centering, and impulsive/broad
    # energy is downweighted by comparison with nearby frequency bins.
    local_bg = percentile_filter(audio_db, 55, size=(15, 1), mode="nearest")
    contrast = audio_db - local_bg
    evidence = np.clip(np.minimum(contrast, 3 * spec.whitened[freq_mask]), 0, 26)
    dt = float(np.median(np.diff(spec.t)))
    tonal = gaussian_filter1d(np.mean(np.sort(evidence, axis=0)[-4:], axis=0), 3.0 / dt)
    # Work off the lower half of the tonalness distribution: two long
    # flyovers can occupy more than half of this short fixture.
    base = np.quantile(tonal, 0.25)
    off_peak = tonal[tonal <= np.median(tonal)]
    spread = 1.4826 * np.median(np.abs(off_peak-base))
    peaks, _ = find_peaks(tonal, distance=max(1, round(55/dt)),
                         prominence=max(2.5, 2.8*spread),
                         height=base + max(2.0, 2.2*spread))
    return f, audio_db, evidence, dt, peaks


def _characterize_peak(spec, audio_db, evidence, f, dt, peak, sound_speed_mps, *, half_window_s):
    center = spec.t[peak]
    take = np.where(abs(spec.t-center) <= half_window_s)[0]
    take = take[::max(1, round(0.5/dt))]
    times = spec.t[take]
    if len(times) < 45:
        raise InsufficientEvidence("A detected tone lacks enough recording before/after it")
    path = _ridge(evidence[:, take], float(np.median(np.diff(f))), dt*(take[1]-take[0]))
    support = evidence[path, take]
    # A fitted trajectory cannot make unsupported bins become observations.
    good = support >= 6.0
    if np.mean(good) < 0.70 or good[:len(good)//3].sum() < 8 or good[-len(good)//3:].sum() < 8:
        raise InsufficientEvidence("A tone ridge has too little independent early/late support")
    if f[0] in f[path[good]] or f[-1] in f[path[good]]:
        raise InsufficientEvidence("Tone ridge lies against the benchmark frequency band edge")
    subbins = path.astype(float)
    mid = (path > 0) & (path < len(f)-1)
    k, j = path[mid], take[mid]
    left, top, right = audio_db[k-1, j], audio_db[k, j], audio_db[k+1, j]
    denom = left - 2*top + right
    offset = np.divide(0.5*(left-right), denom, out=np.zeros_like(denom), where=denom < -1e-8)
    subbins[mid] += np.clip(offset, -0.5, 0.5)
    measured = np.interp(subbins, np.arange(len(f)), f)
    t, measured = times[good], measured[good]
    drop_hz = float(np.median(measured[:8]) - np.median(measured[-8:]))
    if drop_hz < 12:
        raise InsufficientEvidence("A detected ridge lacks a sustained downward Doppler change")
    f_mid = float(np.median(measured))
    fits = [fit_ideal_trace(t, measured, (v, r, f_mid, float(center)), sound_speed_mps)
            for v, r in ((70, 1700), (110, 2200), (145, 3000))]
    fit = min(fits, key=lambda a: a["rmse_hz"])
    cpa = fit["delayed_cpa_audio_s"]
    if not fit["success"] or fit["rmse_hz"] > 2.75 or not t[0]+5 < cpa < t[-1]-5:
        raise InsufficientEvidence("Audio-only initial fit is weak or one-sided")
    event = _event(np.column_stack((t, measured)), fit, sound_speed_mps)
    diagnostics = {"tonal_peak_audio_s":float(center), "supported_fraction":float(np.mean(good)),
                        "drop_hz":drop_hz, "observations":int(len(t)), "initial_ideal_fit":fit}
    return event, diagnostics


def _event(trace, fit, sound_speed, *, field=False):
    f0 = fit["f0_hz"]
    # A turn, climb or a partly clipped pass can bias the ideal straight-line
    # source estimate. Allow the measured flight geometry to correct it.
    margin = max(5., .10*f0) if field else 5.
    return Event(window_s=(float(trace[0, 0]), float(trace[-1, 0])),
                 cpa_audio_s=fit["delayed_cpa_audio_s"], f0_hz=(max(1, f0-margin), f0+margin, .2),
                 speed_mps=(0, sound_speed), slant_m=(0, 12000),
                 trace_points=trace.tolist(), trace_sigma_hz=.75,
                 allowed_engines=("propeller", "jet", "unknown"))


def detect_two_events(spec, sound_speed_mps=343.0):
    """Original two-peak profile; intentionally unchanged for the small demo."""
    events, diagnostics, _ = _detect_two_events(spec, sound_speed_mps)
    return events, diagnostics


def detect_two_events_among_distractors(spec, sound_speed_mps=343.0):
    """Use the same evidence gates; reject invalid peaks rather than all input."""
    return _detect_two_events(spec, sound_speed_mps, reject_bad_candidates=True)


def can_verify(event):
    """Check that the trace has enough independent sections for both fitting and testing."""
    train, blocks = split_trace(event.trace_points, field=True)
    return len(train) >= MIN_TRAIN_OBSERVATIONS and len(blocks) >= MIN_HELDOUT_BLOCKS


def select_disjoint(proposals, max_events):
    """Prefer verifiable sweeps over fragments; never count two harmonics as passes."""
    def rank(proposal):
        event, diag = proposal
        # The shorter side of a pass limits how well we can distinguish
        # changes in slope. For regularly sampled times the sum of squared
        # time offsets grows with duration cubed. Cap at half a short window.
        flank = min(event.cpa_audio_s - event.window_s[0], event.window_s[1] - event.cpa_audio_s)
        balance = max(0., min(1., flank / (WINDOWS_S[0] / 2)))
        quality = diag["audio_quality"] * (1 + diag.get("harmonic_agreement", 0.))
        return can_verify(event), quality*balance**3

    selected = []
    for event, diag in sorted(proposals, key=rank, reverse=True):
        if any(abs(event.cpa_audio_s-other.cpa_audio_s) < 55
               or max(event.window_s[0], other.window_s[0]) <= min(event.window_s[1], other.window_s[1])
               for other, _ in selected):
            continue
        selected.append((event, diag))
        if len(selected) == max_events:
            break
    return sorted(selected, key=lambda item: item[0].cpa_audio_s)


def detect_field_events(spec, sound_speed_mps=343.0, *, max_events=2):
    """Rank independent passes without access to timestamps, positions or tracks."""
    proposals = [(_event(trace, diag["initial_ideal_fit"], sound_speed_mps, field=True), diag)
                 for trace, diag in field_traces(spec, sound_speed_mps)]
    selected = select_disjoint(proposals, max_events)
    return [event for event, _ in selected], {
        "selected": [diag for _, diag in selected],
        "supported_proposals": [diag for _, diag in proposals],
        "rejected": [],
    }
