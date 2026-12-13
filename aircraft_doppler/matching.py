"""Profile admissible flight assignments and clock offsets on one set of observations."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

from .benchmark import XYZ
from .physics import NonSubsonicTrack, emission_samples, received_samples, travel_delay
from .search import _time_offsets

SOUND_MPS = 343.
CLOCK_HALF_S = 80
CLOCK_STEP_S = 1.
MAX_FIELD_EVENTS = 6
LOCAL_HALF_S = 1.
LOCAL_STEP_S = .125
CLOCK_BASINS = 2
TRACE_RMSE_LIMIT_HZ = .85
NEAR_BEST_MSE_HZ2 = .0064
PAIR_MSE_GAP_HZ2 = .0064
MAX_SPAN_M = 400.
# Spatial mode caps apply in addition to retained viable per-pair centers.
STAGES = ((100, 600, 7, 2.0), (25, 250, 6, 0.5))
CLOCKS = np.arange(-CLOCK_HALF_S,CLOCK_HALF_S + CLOCK_STEP_S/2,CLOCK_STEP_S)
LOCAL_OFFSETS = np.arange(-LOCAL_HALF_S,LOCAL_HALF_S + LOCAL_STEP_S/2,LOCAL_STEP_S)

class BudgetExceeded(RuntimeError):
    """Cooperative deadline checked between candidate positions, and before each case."""


def _deadline_check(deadline):
    if deadline is not None and perf_counter() >= deadline:
        raise BudgetExceeded("Wall-clock budget reached; no unfinished case is counted as verified.")


def _trace_loss(curve, obs, band, offsets, coverage=None):
    """Profile f0 analytically within the audio-only band for each clock."""
    arrival, ratio = curve
    absolute = offsets[:,None]+obs[:,0]
    start, stop = coverage if coverage is not None else (obs[0,0], obs[-1,0])
    valid = (offsets >= arrival[0]-start) & (offsets <= arrival[-1]-stop)
    losses = np.full(len(offsets), np.inf)
    f0 = np.full(len(offsets), np.nan)
    if valid.any():
        q = np.interp(absolute[valid],arrival,ratio)
        f = np.clip(np.einsum('ij,j->i',q,obs[:,1])/np.einsum('ij,ij->i',q,q),*band)
        err = q*f[:,None]-obs[:,1]
        losses[valid] = np.einsum('ij,ij->i',err,err)/obs.shape[0]
        f0[valid] = f
    return losses, f0


def _minima(v):
    left = np.r_[np.inf,v[:-1]]
    right = np.r_[v[1:],np.inf]
    mins = np.flatnonzero(np.isfinite(v) & (v <= left) & (v <= right))
    return mins[np.argsort(v[mins],kind="stable")]


def _trace_kernel(obs: np.ndarray):
    """Sparse correlation weights on a regular time grid. Missing frames weigh zero."""
    relative = (obs[:, 0] - obs[0, 0]) / LOCAL_STEP_S
    ticks = np.rint(relative).astype(int)
    if not np.allclose(ticks, relative, atol=1e-7, rtol=0) or ticks[-1] > 8000:
        return None
    stride = int(np.gcd.reduce(ticks))
    if not 1 <= stride <= 16:
        return None
    weights = np.zeros(ticks[-1] // stride + 1)
    weights[ticks // stride] = obs[:, 1]
    return stride, weights, (weights != 0).astype(float), weights @ weights


def _clock_losses(curve, obs, band, clocks, kernel) -> np.ndarray:
    """Profile one flight once, for every covered clock, independent of its partners."""
    if kernel is None:
        return _trace_loss(curve, obs, band, clocks)[0]
    stride, measured, mask, energy = kernel
    # For a fixed offset the quadratic loss is (energy - 2*f*xy + f²*xx)/n.
    # Interpolate the model once. Each phase gives consecutive dot products
    # for observations on the same STFT grid, even with held-out intervals.
    size = (len(clocks) + stride - 1) // stride + len(measured) - 1
    t = clocks[0] + obs[0, 0] + LOCAL_STEP_S * np.arange(size * stride)
    q = np.interp(t, *curve).reshape(size, stride).T.copy()
    xy = np.array([np.correlate(v, measured) for v in q]).T.ravel()[:len(clocks)]
    xx = np.array([np.correlate(v, mask) for v in q*q]).T.ravel()[:len(clocks)]
    f = np.clip(xy/xx, *band)
    return np.maximum(0., (energy + f*(f*xx - 2*xy)) / len(obs))


@dataclass
class _Match:
    flight: str
    aircraft: str
    curve: tuple[np.ndarray, np.ndarray]
    lower: float
    upper: float
    start: int
    stop: int
    bound: float = 0.
    grid_min: float = 0.
    losses: np.ndarray | None = None


class Profile:
    def __init__(self, tracks, events, deadline=None, *, trace_override=None,
                 clock_center_s=0., clock_half_s=CLOCK_HALF_S, field=False, atmosphere=None):
        if not 1 <= len(events) <= MAX_FIELD_EVENTS:
            raise ValueError(f"The ridge profile needs one to {MAX_FIELD_EVENTS} events")
        self.event_groups = tuple(combinations(range(len(events)), min(2, len(events))))
        self.pair_columns = ["flight_pair"] + (["audio_pair"] if len(events) > 2 else [])
        scored_count = min(2, len(events))
        if not np.isfinite(clock_center_s) or not np.isfinite(clock_half_s) or clock_half_s < 0:
            raise ValueError("Invalid clock center or half width")
        self.traces = ([np.asarray(event.trace_points,float) for event in events]
                       if trace_override is None else trace_override)
        if len(self.traces) != len(events) or any(len(t) == 0 for t in self.traces):
            raise ValueError("Expected one nonempty training trace per event")
        self.bands = [e.f0_hz[:2] for e in events]
        self.variation = [float(np.std(t[:, 1])) for t in self.traces]
        if field:
            self.event_groups = tuple(sorted(
                self.event_groups, key=lambda group: -np.prod([self.variation[i] for i in group])))
        self.allowed_engines = [e.allowed_engines for e in events]
        self.coverage = np.asarray([(t[0, 0], t[-1, 0]) for t in self.traces]
                                   if trace_override is None else [e.window_s for e in events])
        self.clock_center = clock_center_s
        self.clock_half = clock_half_s
        self.clock_lo, self.clock_hi = clock_center_s - clock_half_s, clock_center_s + clock_half_s
        self.field = field
        if field:
            if clock_half_s % LOCAL_STEP_S:
                raise ValueError("Field clock bounds must be multiples of the fine clock step")
            self.clocks = self.clock_lo + LOCAL_STEP_S * np.arange(round(2*clock_half_s/LOCAL_STEP_S) + 1)
            self.kernels = [_trace_kernel(t) for t in self.traces]
        else:
            self.clocks = clock_center_s + _time_offsets(clock_half_s, CLOCK_STEP_S)
        self.fields = [*XYZ, "loss_hz2", "flight_pair", "clock_offset_s",
                       *(f"event_{i}_loss_hz2" for i in range(1, scored_count + 1)),
                       *(f"event_{i}_source_hz" for i in range(1, scored_count + 1)), *self.pair_columns[1:]]
        self.flights = []
        self.flows = []
        excluded = 0
        for track in tracks:
            try:
                t, position, velocity, flow = emission_samples(track, SOUND_MPS, .25, atmosphere)
            except NonSubsonicTrack:
                if not field:
                    raise
                excluded += 1
                continue
            self.flights.append((track.flight_id, track.aircraft_id or track.flight_id,
                                 track.engine, t, position, velocity))
            self.flows.append(flow)
        self.end_times = np.array([t[[0, -1]] for _, _, _, t, _, _ in self.flights]).reshape(-1, 2)
        self.end_points = np.array([p[[0, -1]] for _, _, _, _, p, _ in self.flights]).reshape(-1, 2, 3)
        self.end_flow = None
        if atmosphere is not None and self.flights:
            self.end_flow = tuple(np.stack([a[[0, -1]] for a in component])
                                  for component in zip(*self.flows, strict=True))
        self.allowed = np.array([[flight[2] in engines for flight in self.flights]
                                 for engines in self.allowed_engines], dtype=bool)
        self.cache = {}
        self.deadline = deadline
        self.audit = {"tracks_input":len(self.flights), "positions_scored":0, "pairs_scored":0,
                      "global_clock_pair_hypotheses_with_coverage":0, "local_clock_pair_hypotheses_with_coverage":0}
        if field:
            self.audit.update(tracks_input=len(self.flights)+excluded, excluded_segments=excluded)

    def _matches(self, pos) -> list[list[_Match]]:
        # For subsonic motion, arrival time is monotone. Test both ends of
        # every full event before evaluating any flight's interior geometry.
        delta = self.end_points - pos
        ends = self.end_times + travel_delay(delta, SOUND_MPS, self.end_flow)
        lower = np.maximum(self.clock_lo, ends[:, 0] - self.coverage[:, 0, None])
        upper = np.minimum(self.clock_hi, ends[:, 1] - self.coverage[:, 1, None])
        valid = (lower <= upper) & self.allowed
        left = np.searchsorted(self.clocks, lower)
        right = np.searchsorted(self.clocks, upper, side="right")
        options = [[] for _ in self.traces]
        # A source can only produce frequencies inside its permitted band
        # times the extrema of its possible Doppler ratios. Allow each sample
        # to choose freely inside that interval for a conservative lower bound.
        bands = np.empty((*valid.shape, 2))
        for j in np.flatnonzero(valid.any(axis=0)):
            fid, aid, _, te, p, v = self.flights[j]
            samples = received_samples(te, p-pos, v, SOUND_MPS, self.flows[j])
            if samples is None:
                continue
            arrival, ratio = samples
            for i in np.flatnonzero(valid[:, j]):
                lo, hi = lower[i, j], upper[i, j]
                m = _Match(fid, aid, (arrival, ratio), lo, hi, left[i, j], right[i, j])
                if self.field:
                    start, stop = self.coverage[i]
                    # Include both knots bracketing interpolated end samples.
                    a = max(0, arrival.searchsorted(lo+start)-1)
                    b = arrival.searchsorted(hi+stop, side="right")+1
                    q = ratio[a:b]
                    bands[i, len(options[i])] = q.min()*self.bands[i][0], q.max()*self.bands[i][1]
                options[i].append(m)
        if self.field:
            for i, matches in enumerate(options):
                low, high = bands[i, :len(matches)].T
                observed = self.traces[i][:, 1]
                err = np.maximum(0, np.maximum(low[:, None]-observed, observed-high[:, None]))
                floors = np.einsum("ij,ij->i", err, err) / len(observed)
                # A bounded sequence cannot have standard deviation larger
                # than half its range. This also rejects a near-constant curve
                # whose source band straddles most of the measured sweep.
                fmin, fmax = self.bands[i]
                max_sigma = .5*(high-low*(fmax/fmin))
                floors = np.maximum(floors, np.maximum(0, self.variation[i]-max_sigma)**2)
                for match, floor in zip(matches, floors, strict=True):
                    match.bound = match.grid_min = floor
        return options

    def _choices(self, options, indices, limit):
        first = options[indices[0]]
        if len(indices) == 1:
            for m in sorted(first, key=lambda m: m.bound):
                self.audit["global_clock_pair_hypotheses_with_coverage"] += int(m.stop-m.start)
                yield (m,), m.start, m.stop, m.bound
            return
        second = options[indices[1]]
        if not first or not second:
            return
        # Bound memory even in dense traffic. Segment IDs from the same
        # aircraft can never corroborate one another.
        ids = np.asarray([m.aircraft for m in second])
        lower = np.asarray([m.lower for m in second])
        upper = np.asarray([m.upper for m in second])
        bounds = np.asarray([m.bound for m in second])
        left = np.asarray([m.start for m in second])
        right = np.asarray([m.stop for m in second])
        batch = max(1, 65536//len(second))
        for k in range(0, len(first), batch):
            chunk = first[k:k+batch]
            valid = ((np.asarray([m.aircraft for m in chunk])[:, None] != ids)
                     & (np.asarray([m.lower for m in chunk])[:, None] <= upper)
                     & (np.asarray([m.upper for m in chunk])[:, None] >= lower))
            i, j = np.nonzero(valid)
            starts = np.maximum(np.asarray([m.start for m in chunk])[i], left[j])
            stops = np.minimum(np.asarray([m.stop for m in chunk])[i], right[j])
            self.audit["global_clock_pair_hypotheses_with_coverage"] += int(np.maximum(0, stops-starts).sum())
            floors = (np.asarray([m.bound for m in chunk])[i]+bounds[j])/2
            for ix in np.argsort(floors, kind="stable"):
                if floors[ix] > limit():
                    break
                first_match, other = chunk[i[ix]], second[j[ix]]
                if starts[ix] < stops[ix] and first_match.grid_min + other.grid_min > 2*limit():
                    continue
                yield (first_match, other), starts[ix], stops[ix], floors[ix]

    def _offsets(self, indices, matches, start, stop, limit):
        if start >= stop:
            # Even a shared interval narrower than a clock step gets tested.
            lo = max(m.lower for m in matches)
            hi = min(m.upper for m in matches)
            segments = max(2, 2*int(np.ceil((hi-lo)/(2*LOCAL_STEP_S))))
            return np.unique(np.linspace(lo, hi, segments + 1))
        # At a common clock the combined loss is bounded below by the
        # average of each flight's independent minimum. Compute each expensive
        # correlation at most once, and only when it can affect the answer.
        if sum(m.grid_min for m in matches) > limit*len(matches):
            return None
        for i, m in zip(indices, matches, strict=True):
            if m.losses is None:
                clocks = self.clocks[m.start:m.stop]
                if self.field:
                    m.losses = _clock_losses(m.curve, self.traces[i], self.bands[i], clocks, self.kernels[i])
                else:
                    m.losses = _trace_loss(m.curve, self.traces[i], self.bands[i], clocks, self.coverage[i])[0]
                m.grid_min = m.losses.min()
                if sum(item.grid_min for item in matches) > limit*len(matches):
                    return None
        scores = matches[0].losses[start-matches[0].start:stop-matches[0].start]
        if len(matches) == 2:
            other = matches[1]
            scores = (scores + other.losses[start-other.start:stop-other.start])/2
        if self.field:
            k = scores.argmin()
            return self.clocks[start+k:start+k+1] if scores[k] <= limit else None

        # Preserve the historical benchmark's two coarse basins and tie order.
        basins = []
        for k in _minima(scores):
            clock = self.clocks[start+k]
            if all(abs(clock-p) > 2*LOCAL_HALF_S for p in basins):
                basins.append(clock)
                if len(basins) == CLOCK_BASINS:
                    break
        if not basins:
            return None
        offsets = np.concatenate(([basins[0]], *(clock + LOCAL_OFFSETS for clock in basins)))
        return offsets[(offsets >= self.clock_lo) & (offsets <= self.clock_hi)]

    def at(self, pos):
        if pos in self.cache:
            return self.cache[pos]
        _deadline_check(self.deadline)
        options = self._matches(pos)
        rows = []
        # A row worse than its cell's best by more than every downstream
        # margin cannot seed a mode, change a tie or expand spatial support.
        margin = max(NEAR_BEST_MSE_HZ2, PAIR_MSE_GAP_HZ2, *(stage[3] for stage in STAGES))
        limit = np.inf
        def cutoff():
            return limit

        for indices in self.event_groups:
            suffix = (",".join(map(str, indices)),) if "audio_pair" in self.pair_columns else ()
            for matches, start, stop, bound in self._choices(options, indices, cutoff):
                if bound > limit:
                    continue
                offsets = self._offsets(indices, matches, start, stop, limit)
                if offsets is None:
                    continue
                profiled = [_trace_loss(m.curve, self.traces[i], self.bands[i], offsets, self.coverage[i])
                            for i, m in zip(indices, matches, strict=True)]
                losses, sources = zip(*profiled)
                total = np.mean(losses, axis=0)
                self.audit["local_clock_pair_hypotheses_with_coverage"] += int(np.isfinite(total).sum())
                k = int(np.argmin(total))
                if not np.isfinite(total[k]) or total[k] > limit:
                    continue
                if self.field:
                    limit = min(limit, total[k] + margin + 1.e-7)
                rows.append((*pos, total[k], "|".join(m.flight for m in matches), offsets[k],
                             *(loss[k] for loss in losses), *(f[k] for f in sources), *suffix))
        self.audit["positions_scored"] += 1
        self.audit["pairs_scored"] += len(rows)
        self.cache[pos] = [row for row in rows if row[3] <= limit]
        return self.cache[pos]

    def _table(self, rows):
        return pd.DataFrame(rows,columns=self.fields).sort_values(
            ["loss_hz2","x_m","y_m","flight_pair"],kind="stable").reset_index(drop=True)

    def table(self, points):
        return self._table([row for pos in points for row in self.at(pos)])

    def pool(self, workers):
        """Send read-only flight arrays once per worker, never the recordings."""
        return ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(self,))

    def cached_table(self, points=None):
        """Rank completed position scores without running any more search."""
        if points is None:
            points = self.cache
        return self._table([row for pos in points for row in self.cache[pos]])


def _start_worker(profile):
    global _worker
    _worker = profile


def _score_batch(points):
    """Return complete cells only. The parent owns the cross-stage cache."""
    _worker.cache = {}
    before = _worker.audit.copy()
    for point in points:
        try:
            _worker.at(point)
        except BudgetExceeded:
            break
    changes = {key: value-before[key] for key, value in _worker.audit.items()}
    return _worker.cache, changes
