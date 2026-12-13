"""Audio-only fits to pitch traces from a straight flyover.

Use these curves to help find passes and to challenge inconsistent flight
matches. Only the full track model can support a recorder position.
"""
import numpy as np
from scipy.optimize import least_squares


def _straight_emission(s, v, r, c):
    denominator = c*c-v*v
    return (c*c*s - np.sqrt(c*c*v*v*s*s + denominator*r*r)) / denominator


def ideal_received_frequency(audio_time_s, speed_mps, slant_cpa_m, f0_hz, delayed_cpa_s, c=343.0):
    if not 0 < speed_mps < c or slant_cpa_m <= 0 or f0_hz <= 0:
        raise ValueError("Positive frequency, distance and subsonic speed required")
    s = np.asarray(audio_time_s)-delayed_cpa_s+slant_cpa_m/c
    tau = _straight_emission(s, speed_mps, slant_cpa_m, c)
    distance = np.hypot(slant_cpa_m,speed_mps*tau)
    rdot = speed_mps*speed_mps*tau/distance
    return f0_hz/(1+rdot/c)


def fit_ideal_trace(times, frequencies, initial, c=343.0):
    times,frequencies = np.asarray(times,float),np.asarray(frequencies,float)
    if len(times) < 12 or times.shape != frequencies.shape or not np.all(np.isfinite(times)) or not np.all(np.isfinite(frequencies)) or np.any(np.diff(times) <= 0):
        raise ValueError("Trace needs >=12 finite ordered time/frequency observations")
    def residual(p):
        return ideal_received_frequency(times,*p,c)-frequencies
    lower = [1,10,1,times[0]-120]
    upper = [c*0.95,50000,10000,times[-1]+120]
    fitted = least_squares(residual,initial,bounds=(lower,upper),loss="soft_l1",f_scale=0.5,x_scale="jac")
    names = ["speed_mps","slant_cpa_m","f0_hz","delayed_cpa_audio_s"]
    result = dict(zip(names,map(float,fitted.x)))
    result.update({"rmse_hz":float(np.sqrt(np.mean(residual(fitted.x)**2))),
                   "success":bool(fitted.success),"warning":"Ideal constant-speed approximation only. Bounds are not confidence intervals; inspect residuals before pruning."})
    return result


def fit_changing_speed(training, predict_at, reference, c, *, scale_hz=.5):
    """Check a straight flight whose speed changes by up to 0.3 m/s each second.

    Fit the training sound only. The extra parameter is for challenging
    a catalogue match and never contributes to a reported location.
    """
    t, hz = training.T
    start = [reference[k] for k in ("speed_mps", "slant_cpa_m", "f0_hz", "delayed_cpa_audio_s")]

    def predict(times, params):
        v, r, f0, mid, a = params
        s = times-mid+r/c
        # Sound reaches the recorder at u + range(u)/c. Start from the
        # constant-speed solution and solve for the emission time u.
        u = _straight_emission(s, v, r, c)
        for _ in range(5):
            x = u*(v+.5*a*u)
            speed = v+a*u
            if np.any((speed <= 0) | (speed >= c)):
                return None
            distance = np.hypot(x, r)
            rate = 1 + speed*x/(distance*c)
            mismatch = u + distance/c - s
            if np.max(abs(mismatch)) < 1.e-7:
                return f0/rate
            u -= mismatch/rate
        return None

    def residual(params):
        value = predict(t, params)
        return value-hz if value is not None else np.full(len(t), 1.e4)

    bounds = ([1., 10., 1., t[0]-120., -.3], [.95*c, 50000., 10000., t[-1]+120., .3])
    fit = least_squares(residual, [*start, 0.], bounds=bounds, loss="soft_l1", f_scale=scale_hz,
                        x_scale="jac", max_nfev=60)
    if not fit.success:
        return None
    prediction = predict(predict_at, fit.x)
    if prediction is None:
        return None
    return float(fit.x[-1]), float(np.mean(fit.fun**2)), prediction
