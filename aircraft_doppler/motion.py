"""Estimate a smooth local trajectory from one segment of flight reports.

Only the aircraft measurements enter this step. Positions are in metres in
the search area's east, north, up frame. A missing velocity is a row of NaNs.
"""
import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.linalg import solveh_banded
from scipy.ndimage import median_filter

RATE_WEIGHT_S = 8.
WINDOW = 9


def _difference_matrix(weight, anchor):
    """Banded normal matrix for squared differences plus position anchors."""
    system = np.zeros((2, len(weight) + 1))
    system[0] = anchor
    system[0, 1:] += weight
    system[0, :-1] += weight
    system[1, :-1] = -weight
    return system


def _adjacent_speeds(times, velocities, tangent):
    """Bridge short speed gaps only for checking the distance travelled."""
    speed = np.linalg.norm(velocities[:, :2], axis=1)
    known = np.isfinite(speed)
    direction = velocities[:, :2]
    if not known.all() and known.sum() >= 3:
        t = times[known]
        inside = (times > t[0]) & (times < t[-1]) & ~known
        right = np.searchsorted(t, times[inside])
        fill = np.flatnonzero(inside)[t[right] - t[right - 1] <= 20.]
        speed[fill] = np.interp(times[fill], t, speed[known])
        direction = direction.copy()
        direction[fill] = tangent[fill] * speed[fill, None]
    return speed, direction


def _correct_along_track(times, points, velocities):
    """Correct local timing spikes without altering height or reported time."""
    if velocities is None or len(times) < 5:
        return points
    dt = np.diff(times)
    travel = np.diff(points[:, :2], axis=0)
    distance = np.linalg.norm(travel, axis=1)
    course = travel / np.maximum(1., distance)[:, None]
    # A stale heading should never rotate a path sideways.
    tangent = np.vstack([course[0], course]) + np.vstack([course, course[-1]])
    tangent /= np.maximum(.01, np.linalg.norm(tangent, axis=1))[:, None]
    speed, direction = _adjacent_speeds(times, velocities, tangent)
    average = .5 * (speed[1:] + speed[:-1])
    alignment = np.sum(course * (direction[1:] + direction[:-1]), axis=1)
    # Chord / arc is about 1 - angle²/24 for a small change of heading.
    turn = np.sum(tangent[1:] * tangent[:-1], axis=1)
    residual = average * dt * (1. - (1. - turn) / 12.) - distance
    valid = ((average >= 25.) & (alignment > 1.85 * average) & (turn > .75)
             & (abs(residual) <= 1.4 * average))
    if not valid.any():
        return points

    # A late report shortens one leg and lengthens another. Detect it
    # relative to the local median so a sustained speed bias is ignored.
    integrated = np.r_[0., np.cumsum(np.where(valid, residual, 0.))]
    offset = integrated - median_filter(integrated, size=9, mode="nearest")
    limit = np.maximum(.25 * speed, 12.)
    spikes = abs(offset) > limit
    if not spikes.any():
        return points

    # Solve for offsets along the path in metres. Match each difference
    # to its distance residual, giving less weight to doubtful positions.
    weight = np.where(valid, (15. / dt)**2, 0.)
    system = _difference_matrix(weight, 0.)
    moved = weight * np.where(valid, residual, 0.)
    rhs = np.zeros(len(times))
    rhs[1:] += moved
    rhs[:-1] -= moved
    scale = np.where(np.isfinite(speed), limit * (2. / 3.), np.inf)
    for _ in range(2):
        matrix = system.copy()
        matrix[0] += np.minimum(1., (scale / np.maximum(abs(offset), 1.))**2)
        offset = solveh_banded(matrix, rhs, lower=True)

    # Taper to zero outside the affected stretch and cap the adjustment.
    influence = np.convolve(spikes.astype(float), np.hanning(19), mode="full")[9:-9]
    bound = 1.4 * np.nan_to_num(speed)
    offset = np.clip(offset, -bound, bound) * np.minimum(1., influence)
    corrected = points.copy()
    corrected[:, :2] += offset[:, None] * tangent
    return corrected


def _adjust_positions(times, points, velocities):
    """Blend positions and measured displacement without filling gaps.

    For each reliable interval, penalize (x[i+1]-x[i])/dt differing
    from its mean reported velocity, in addition to the squared position
    errors. Only neighboring points interact, giving a tridiagonal solve.
    """
    if velocities is None:
        return points, 0
    dt = np.diff(times)
    mean = .5*(velocities[1:]+velocities[:-1])
    error = np.linalg.norm(np.diff(points, axis=0)/dt[:, None]-mean, axis=1)
    # Weight a 1 m/s error like an 8 m position error. Reduce the influence
    # of inconsistent telemetry above 2 m/s and ignore it entirely at 8 m/s.
    valid = error < 8.
    if not valid.any():
        return points, 0
    weight = np.where(valid, RATE_WEIGHT_S**2 * 2./np.maximum(error, 2.), 0.)
    system = _difference_matrix(weight / dt**2, 1.)
    rhs = points.copy()
    shift = np.nan_to_num(mean)*(weight/dt)[:, None]
    rhs[1:] += shift
    rhs[:-1] -= shift
    return solveh_banded(system, rhs, lower=True), int(valid.sum())


def _turn_rate(dt, rates, known):
    """Local heading change in radians/s, unwrapped about the average heading."""
    east, north = rates[:, :, 0], rates[:, :, 1]
    x, y = east.sum(1)[:, None], north.sum(1)[:, None]
    heading = np.arctan2(north*x - east*y, east*x + north*y)
    center = (dt*known).sum(1) / np.maximum(known.sum(1), 1)
    time = (dt - center[:, None])*known
    omega = (time*heading).sum(1) / np.maximum(1., (time*time).sum(1))
    # Small turns already fit the quadratic. Avoid wrapping a steep turn.
    omega[(abs(omega) < .0035) | (abs(omega)*np.ptp(dt, axis=1) > 2.5)] = 0.
    return omega


def _motion_fit(dt, observed, rates, known, weight, omega=None):
    """Jointly fit position and its derivative for each sliding window."""
    # With no turn this is p0 + v0*t + a*t²/2. For a steady turn use
    # sin(wt)/w and (1-cos(wt))/w² instead. sinc gives the limits at w=0.
    if omega is None:
        first, second, rate = dt, .5 * dt**2, np.ones_like(dt)
    else:
        angle = dt * omega[:, None]
        first = dt * np.sinc(angle / np.pi)
        second = .5 * (dt * np.sinc(angle / (2*np.pi)))**2
        rate = np.cos(angle)
    x = np.stack((np.ones_like(dt), first, second), axis=-1)
    dx = np.stack((np.zeros_like(dt), rate, first), axis=-1)*known[..., None]
    design = np.concatenate((x, dx * weight), axis=1)
    target = np.concatenate((observed, rates * weight), axis=1)
    transpose = design.transpose(0, 2, 1)
    coeff = np.linalg.solve(transpose @ design, transpose @ target)
    predicted = x @ coeff
    pos_error = ((predicted - observed)**2).sum(axis=(1, 2))
    rate_error = ((dx @ coeff - rates)**2).sum(axis=(1, 2))
    return predicted, pos_error, rate_error


def _local_motion(times, points, velocities, baseline, width=WINDOW):
    """Use the longer, smoother fit only where both positions and rates agree."""
    if len(times) < width or np.diff(times).min() < .25:
        return baseline
    start = np.arange(len(times) - width + 1)
    rows = start[:, None] + np.arange(width)
    middle = rows[:, width // 2]
    dt = times[rows] - times[middle, None]
    observed = points[rows] - points[middle, None]
    rates = velocities[rows]
    known = np.isfinite(rates).all(axis=2)
    rate_count = known.sum(axis=1)
    rates = np.where(known[..., None], rates, 0.)
    if width == WINDOW:
        predicted, pos, speed = _motion_fit(dt, observed, rates, known, RATE_WEIGHT_S)
        position_limit, duration_limit = 12., 60.
    else:
        omega = _turn_rate(dt, rates, known)
        xy, p, v = _motion_fit(dt, observed[:, :, :2], rates[:, :, :2], known, 10., omega)
        z, q, w = _motion_fit(dt, observed[:, :, 2:], rates[:, :, 2:], known, 10.)
        predicted = np.concatenate((xy, z), axis=-1)
        pos, speed = p + q, v + w
        position_limit, duration_limit = 10., 135.

    # Leave inconsistent measurements to the short-window estimate.
    pos /= width - 3
    speed /= np.maximum(1, rate_count - 2)
    # Normalized by the position limit and a 1 m/s RMS speed limit.
    disagreement = np.maximum(pos / position_limit**2, speed)
    influence = (1. / (1. + disagreement**3) if width == WINDOW
                 else np.clip(2. - 2.*disagreement, 0., 1.))
    influence[(rate_count < .55*width) | (np.ptp(dt, axis=1) > duration_limit)] = 0.

    mass = np.zeros(len(times))
    correction = np.zeros_like(points)
    for k, weight in enumerate(np.hanning(width + 2)[1:-1]):
        selected = slice(k, k + len(start))
        delta = points[middle] + predicted[:, k] - baseline[selected]
        mass[selected] += weight
        correction[selected] += weight * influence[:, None] * delta
    return baseline + correction / mass[:, None]


def fit_positions(times, points, velocities):
    """Smooth one flight independently, preserving the original sample times."""
    measured = _correct_along_track(times, points, velocities)
    fitted, count = _adjust_positions(times, measured, velocities)
    # Differentiating a spline through quantized reports magnifies small
    # errors. Coarse altitudes need more smoothing without velocity data.
    if len(times) >= 5:
        penalties = (10.,) * 3 if count else (20., 20., 75.)
        fitted = np.column_stack([
            make_smoothing_spline(times, x, lam=penalty)(times)
            for x, penalty in zip(fitted.T, penalties, strict=True)
        ])
    if count and len(times) >= WINDOW:
        # Start locally. A second scale follows the reporting cadence,
        # aiming for about 100 s across an entire pass.
        cadence = np.median(np.diff(times))
        width = int(np.clip(round(100 / cadence), 11, 27)) | 1
        for size in sorted({WINDOW, 13, width}):
            fitted = _local_motion(times, measured, velocities, fitted, size)
    return fitted, count
