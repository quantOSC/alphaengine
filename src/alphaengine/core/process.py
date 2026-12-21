"""Named data-generating processes for equity research.

THE MODELING SUITE THE REST OF THE LIBRARY WAS MISSING. IC, Fama-MacBeth and
HRP measure a path the caller already has. These estimate a LAW for that path
(OU, GBM, jumps, GARCH) and, when asked, stress a book under Monte Carlo draws
from that law. Paths stay on this machine. Figures that travel are scalars,
bucketed sketches, histograms and quantile bands.

DISCRETE TIME, DAILY DT=1. Continuous SDEs are written as their exact or Euler
maps so a study reproduces. Seeds are explicit: the same inputs and seed return
the same figures on every machine.

TRIAL COUNT HONESTY. A Monte Carlo stress records `n_trials = n_paths` with
`n_trials_source = monte_carlo`. An unrecorded path count cannot reach `edge`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .rates import cash_rate, rate_fields
from .series_shapes import series_values

__all__ = [
    "ou_calibrate",
    "ou_simulate",
    "gbm_calibrate",
    "jump_calibrate",
    "garch_calibrate",
    "dgp_stress",
    "as_series",
    "sketch_curve",
    "sketch_band",
    "histogram",
]

_RND = 6
SKETCH = 256
HIST_BINS = 24
MIN_OBS = 30
MAX_PATHS = 512


def as_series(values: Any) -> np.ndarray:
    """One numeric series. Dated maps are sorted; anything else is empty."""
    arr, _ = series_values(values)
    if arr.ndim == 1 and arr.size:
        return arr[np.isfinite(arr)]
    try:
        out = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float)
    return out[np.isfinite(out)]


def sketch_curve(values: np.ndarray | list[float], *, max_points: int = SKETCH) -> list[dict[str, Any]]:
    """Position-bucketed `{i, v}` sketch. Never longer than `max_points`."""
    arr = np.asarray(list(values), dtype=float)
    n = int(arr.size)
    if n == 0:
        return []
    k = min(int(max_points), n)
    bounds = [round(i * n / k) for i in range(k + 1)]
    out: list[dict[str, Any]] = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        if hi <= lo:
            continue
        out.append({"i": hi - 1, "v": round(float(arr[lo:hi][-1]), _RND)})
    return out


def sketch_band(
    lo: np.ndarray, mid: np.ndarray, hi: np.ndarray, *, max_points: int = SKETCH
) -> list[dict[str, Any]]:
    """Fan chart `{i, lo, mid, hi}` from three aligned paths."""
    n = min(len(lo), len(mid), len(hi))
    if n == 0:
        return []
    k = min(int(max_points), n)
    bounds = [round(i * n / k) for i in range(k + 1)]
    out: list[dict[str, Any]] = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        if b <= a:
            continue
        i = b - 1
        out.append(
            {
                "i": i,
                "lo": round(float(lo[i]), _RND),
                "mid": round(float(mid[i]), _RND),
                "hi": round(float(hi[i]), _RND),
            }
        )
    return out


def histogram(values: np.ndarray | list[float], *, bins: int = HIST_BINS) -> dict[str, Any]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n_bins = max(4, min(int(bins), 48))
    if arr.size == 0:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(arr, bins=n_bins)
    return {
        "edges": [round(float(e), _RND) for e in edges],
        "counts": [int(c) for c in counts],
    }


def _sharpe(
    returns: np.ndarray, *, risk_free_rate: float | None = None, periods_per_year: int = 252
) -> float | None:
    r = returns[np.isfinite(returns)]
    if r.size < 2:
        return None
    sd = float(r.std(ddof=1))
    if sd == 0 or not math.isfinite(sd):
        return None
    ppy = max(int(periods_per_year), 1)
    annual, _, _ = cash_rate(risk_free_rate)
    excess = float(r.mean()) - annual / ppy
    return float(excess / sd * math.sqrt(ppy))


def ou_calibrate(values: Any, *, dt: float = 1.0) -> dict[str, Any]:
    """Exact AR(1) map of a discrete OU: kappa, theta, sigma, half_life.

    X_t = theta*(1-phi) + phi*X_{t-1} + eps, phi = exp(-kappa*dt).
    None figures when the series is too short or not mean-reverting (phi not
    in (0, 1)).
    """
    x = as_series(values)
    n = int(x.size)
    empty = {
        "kappa": None,
        "theta": None,
        "sigma": None,
        "half_life": None,
        "phi": None,
        "n_obs": n,
        "method": "ou",
        "mean_reverting": False,
        "path_sketch": sketch_curve(x),
    }
    if n < MIN_OBS:
        return empty
    y, lag = x[1:], x[:-1]
    A = np.column_stack([np.ones(len(lag)), lag])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, phi = float(coef[0]), float(coef[1])
    if not (0.0 < phi < 1.0) or not math.isfinite(phi):
        empty["phi"] = round(phi, _RND) if math.isfinite(phi) else None
        return empty
    dt = max(float(dt), 1e-9)
    kappa = -math.log(phi) / dt
    theta = a / (1.0 - phi)
    resid = y - (a + phi * lag)
    var_e = float(np.mean(resid**2))
    denom = 1.0 - phi * phi
    sigma = math.sqrt(max(var_e * 2.0 * kappa / denom, 0.0)) if denom > 0 else math.sqrt(max(var_e, 0.0))
    half = math.log(2.0) / kappa if kappa > 0 else None
    return {
        "kappa": round(kappa, _RND),
        "theta": round(theta, _RND),
        "sigma": round(sigma, _RND),
        "half_life": None if half is None else round(half, _RND),
        "phi": round(phi, _RND),
        "n_obs": n,
        "method": "ou",
        "mean_reverting": True,
        "path_sketch": sketch_curve(x),
    }


def ou_simulate(
    *,
    kappa: float,
    theta: float,
    sigma: float,
    n_obs: int,
    n_paths: int = 200,
    x0: float | None = None,
    dt: float = 1.0,
    seed: int = 7,
) -> dict[str, Any]:
    """Euler paths of an OU. Raw paths stay with the caller via `paths`."""
    n = max(int(n_obs), 2)
    p = max(1, min(int(n_paths), MAX_PATHS))
    rng = np.random.default_rng(int(seed))
    dt = max(float(dt), 1e-9)
    start = float(theta if x0 is None else x0)
    phi = math.exp(-float(kappa) * dt)
    if abs(float(kappa)) > 1e-12:
        shock = float(sigma) * math.sqrt(max((1.0 - phi * phi) / (2.0 * float(kappa)), 0.0))
    else:
        shock = float(sigma) * math.sqrt(dt)
    paths = np.empty((p, n), dtype=float)
    paths[:, 0] = start
    z = rng.normal(0.0, 1.0, size=(p, n - 1))
    for t in range(1, n):
        prev = paths[:, t - 1]
        paths[:, t] = float(theta) * (1.0 - phi) + phi * prev + shock * z[:, t - 1]
    lo = np.quantile(paths, 0.10, axis=0)
    mid = np.quantile(paths, 0.50, axis=0)
    hi = np.quantile(paths, 0.90, axis=0)
    terminal = paths[:, -1]
    hit = []
    band = 0.1 * abs(theta) + 1e-9
    for row in paths:
        ix = np.where(np.abs(row - theta) <= band)[0]
        hit.append(float(ix[0]) if len(ix) else float(n))
    return {
        "n_obs": n,
        "n_paths": p,
        "n_trials": p,
        "n_trials_source": "monte_carlo",
        "method": "ou",
        "kappa": round(float(kappa), _RND),
        "theta": round(float(theta), _RND),
        "sigma": round(float(sigma), _RND),
        "terminal_mean": round(float(terminal.mean()), _RND),
        "terminal_vol": round(float(terminal.std(ddof=1)), _RND) if p > 1 else None,
        "hit_time_median": round(float(np.median(hit)), _RND),
        "mean_path": sketch_curve(mid),
        "band": sketch_band(lo, mid, hi),
        "paths": paths,
    }


def _extract_returns_with_kind(values: Any, *, kind: str | None = None) -> tuple[np.ndarray, bool]:
    """Return ``(series, is_log_returns)``.

    ``is_log_returns`` is True when log-differenced from prices and False when
    caller-supplied simple returns were passed directly.
    """
    inferred_kind = kind
    if inferred_kind is None and isinstance(values, dict):
        if "returns" in values:
            inferred_kind = "returns"
        elif "close" in values or "prices" in values:
            inferred_kind = "prices"

    x = as_series(values)
    if x.size == 0:
        return x, False

    if inferred_kind is not None:
        k = str(inferred_kind).lower().strip()
        if k in ("prices", "price"):
            if np.any(x <= 0):
                raise ValueError("kind='prices' requires strictly positive values (cannot take log of <= 0).")
            return (np.diff(np.log(x)) if x.size >= 2 else np.asarray([], dtype=float)), True
        if k in ("returns", "return"):
            return x, False
        raise ValueError(f"kind must be 'prices' or 'returns', got {kind!r}.")

    # Auto-detect when unambiguous; refuse ambiguous positive series near 1.0
    med = float(np.median(np.abs(x)))
    if np.all(x > 0):
        if med > 1.5:
            return (np.diff(np.log(x)) if x.size >= 2 else np.asarray([], dtype=float)), True
        raise ValueError(
            f"Ambiguous all-positive series with median {med:.4f}; "
            "pass kind='prices' (e.g. normalized equity curve) or kind='returns' explicitly."
        )
    if med > 0.5:
        raise ValueError(
            f"Ambiguous series with non-positive values and median |x|={med:.4f}; "
            "pass kind='prices' or kind='returns' explicitly."
        )
    return x, False


def _extract_returns(values: Any, *, kind: str | None = None) -> np.ndarray:
    """Extract a 1-D return series from ``values``, given ``kind='prices'|'returns'`` or unambiguous shape."""
    r, _is_log = _extract_returns_with_kind(values, kind=kind)
    return r


def gbm_calibrate(values: Any, *, kind: str | None = None) -> dict[str, Any]:
    """Log-return moments of a price (or return) series. Discrete GBM."""
    x = as_series(values)
    if x.size < 3 and kind != "returns":
        return {"mu": None, "sigma": None, "n_obs": int(x.size), "method": "gbm"}
    r, is_log = _extract_returns_with_kind(values, kind=kind)
    r = r[np.isfinite(r)]
    if not is_log:
        r = r[r > -1.0]
        r = np.log1p(r)
    if r.size < 2:
        return {"mu": None, "sigma": None, "n_obs": int(x.size), "method": "gbm"}
    return {
        "mu": round(float(r.mean()), _RND),
        "sigma": round(float(r.std(ddof=1)), _RND),
        "n_obs": int(r.size),
        "method": "gbm",
    }


def jump_calibrate(values: Any, *, z: float = 3.0, kind: str | None = None) -> dict[str, Any]:
    """Merton-style split: diffusion vs rare jumps at |r - median| > z * robust scale."""
    x = as_series(values)
    n = int(x.size)
    empty = {
        "mu": None,
        "sigma": None,
        "jump_lambda": None,
        "jump_mu": None,
        "jump_sigma": None,
        "n_jumps_named": 0,
        "n_obs": n,
        "method": "jump",
    }
    if n < MIN_OBS:
        return empty
    r = _extract_returns(values, kind=kind)
    r = r[np.isfinite(r)]
    if r.size < MIN_OBS:
        empty["n_obs"] = int(r.size)
        return empty
    med_r = float(np.median(r))
    mad = float(np.median(np.abs(r - med_r))) * 1.4826
    scale = mad if mad > 1e-12 else float(r.std(ddof=1))
    thresh = float(z) * scale
    jumps = np.abs(r - med_r) > thresh
    n_j = int(jumps.sum())
    diff = r[~jumps]
    jmp = r[jumps]
    return {
        "mu": round(float(diff.mean()), _RND) if diff.size else None,
        "sigma": round(float(diff.std(ddof=1)), _RND) if diff.size > 1 else None,
        "jump_lambda": round(n_j / float(r.size), _RND),
        "jump_mu": round(float(jmp.mean()), _RND) if jmp.size else 0.0,
        "jump_sigma": round(float(jmp.std(ddof=1)), _RND) if jmp.size > 1 else 0.0,
        "n_jumps_named": n_j,
        "n_obs": int(r.size),
        "method": "jump",
        "threshold": round(thresh, _RND),
    }


def garch_calibrate(values: Any, *, kind: str | None = None, maxiter: int | None = None) -> dict[str, Any]:
    """GARCH(1,1) QMLE fit on demeaned percent returns ((r - mu) * 100), rescaled to decimal units.

    Persistence is alpha + beta, clipped below 1. Reports ``converged=False``
    (and ``None`` parameter estimates, never silently returning ``x0``) when
    SLSQP fails, when fitted parameters stay within ``1e-6`` of ``x0``, or when
    the projected gradient norm is large.
    """
    x = as_series(values)
    empty_early: dict[str, Any] = {
        "mu": None,
        "omega": None,
        "alpha": None,
        "beta": None,
        "persistence": None,
        "n_obs": int(x.size),
        "method": "garch",
        "converged": False,
        "vol_path": [],
        "var_path": None,
    }
    if x.size < MIN_OBS:
        return empty_early
    r = _extract_returns(values, kind=kind)
    r = r[np.isfinite(r)]
    n = int(r.size)
    empty: dict[str, Any] = {
        "mu": None,
        "omega": None,
        "alpha": None,
        "beta": None,
        "persistence": None,
        "n_obs": n,
        "method": "garch",
        "converged": False,
        "vol_path": [],
        "var_path": None,
    }
    if n < MIN_OBS:
        return empty

    # Demean before fitting so non-zero drift does not inflate conditional variance.
    # Fit on percent residuals (eps * 100) so omega, alpha, beta are O(0.01..1.0),
    # then rescale omega and var_path by 1e-4 back to decimal return units.
    mu_r = float(r.mean())
    eps = r - mu_r
    r_pct = eps * 100.0
    var0_pct = float(np.mean(r_pct**2))
    if not math.isfinite(var0_pct) or var0_pct <= 1e-18:
        return empty
    r2_pct = r_pct**2

    def nll(p: np.ndarray) -> float:
        omega_p, alpha, beta = float(p[0]), float(p[1]), float(p[2])
        if omega_p <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        s2 = var0_pct
        acc = 0.0
        for x2_t in r2_pct:
            s2 = max(s2, 1e-12)
            acc += math.log(s2) + x2_t / s2
            s2 = omega_p + alpha * x2_t + beta * s2
        return 0.5 * acc

    x0 = np.array([var0_pct * 0.05, 0.05, 0.90], dtype=float)
    if maxiter is not None and int(maxiter) <= 0:
        return empty

    bounds = [(1e-8, None), (0.0, 0.999), (0.0, 0.999)]
    cons = {"type": "ineq", "fun": lambda p: 0.998 - p[1] - p[2]}
    opts = {"maxiter": int(maxiter)} if maxiter is not None else None
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Values in x were outside bounds during a minimize step",
            category=RuntimeWarning,
        )
        result = minimize(
            nll,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            tol=1e-8,
            options=opts,
        )

    p_hat = np.asarray(result.x, dtype=float)
    moved_from_x0 = not np.allclose(p_hat, x0, atol=1e-6, rtol=0.0)
    proj_grad_ok = False
    if hasattr(result, "jac") and result.jac is not None:
        g = np.asarray(result.jac, dtype=float).copy()
        if g.size == 3 and np.all(np.isfinite(g)):
            for idx, (lb, ub) in enumerate(bounds):
                if lb is not None and p_hat[idx] <= lb + 1e-6 and g[idx] > 0:
                    g[idx] = 0.0
                if ub is not None and p_hat[idx] >= ub - 1e-6 and g[idx] < 0:
                    g[idx] = 0.0
            if p_hat[1] + p_hat[2] >= 0.998 - 1e-5 and (g[1] + g[2]) < 0:
                tang = 0.5 * (g[1] - g[2])
                g[1] = tang
                g[2] = -tang
            proj_grad_norm = float(np.linalg.norm(g) / max(n, 1))
            proj_grad_ok = math.isfinite(proj_grad_norm) and proj_grad_norm < 1e-2

    converged = bool(result.success) and moved_from_x0 and proj_grad_ok
    if not converged:
        return empty

    omega_pct, alpha, beta = float(p_hat[0]), float(p_hat[1]), float(p_hat[2])
    omega = omega_pct * 1e-4
    var0 = var0_pct * 1e-4
    persist = alpha + beta
    s2 = var0
    var_path = np.empty(n)
    for i, e_t in enumerate(eps):
        s2 = max(s2, 1e-18)
        var_path[i] = s2
        s2 = omega + alpha * e_t * e_t + beta * s2
    vol = np.sqrt(var_path)
    return {
        "mu": round(mu_r, _RND),
        # Keep full precision for omega (daily omega is O(1e-7..1e-5); rounding to 6dp truncates it to 0.0).
        "omega": float(omega),
        "alpha": round(alpha, _RND),
        "beta": round(beta, _RND),
        "persistence": round(persist, _RND),
        "n_obs": n,
        "method": "garch",
        "converged": True,
        "vol_path": sketch_curve(vol),
        "var_path": var_path,
    }


def _cal_float(cal: dict[str, Any], key: str, default: float) -> float:
    val = cal.get(key)
    return float(default if val is None else val)


def _simulate_returns(dgp: str, n: int, cal: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    if dgp == "ou":
        if (
            not cal.get("mean_reverting")
            or cal.get("kappa") is None
            or cal.get("theta") is None
            or cal.get("sigma") is None
        ):
            raise ValueError("OU calibration is not mean-reverting; refusing to simulate OU paths.")
        kappa = float(cal["kappa"])
        theta = float(cal["theta"])
        sigma = float(cal["sigma"])
        phi = float(cal.get("phi") if cal.get("phi") is not None else math.exp(-kappa))
        shock_sd = sigma * math.sqrt(max((1.0 - phi * phi) / (2.0 * kappa), 0.0)) if kappa > 1e-12 else sigma
        x = np.empty(n + 1, dtype=float)
        x[0] = theta
        z = rng.normal(0.0, 1.0, n)
        for t in range(1, n + 1):
            x[t] = theta * (1.0 - phi) + phi * x[t - 1] + shock_sd * z[t - 1]
        # Convert positive level paths via x_t / x_{t-1} - 1 (flooring positive levels
        # so simulated prices remain strictly positive), or log-spread paths via exp(dx) - 1.
        if theta > 0.0:
            x_pos = np.maximum(x, 1e-8)
            return x_pos[1:] / x_pos[:-1] - 1.0
        return np.expm1(np.diff(x))
    if dgp == "jump":
        mu = _cal_float(cal, "mu", 0.0)
        sig = _cal_float(cal, "sigma", 0.01)
        lam = _cal_float(cal, "jump_lambda", 0.0)
        jmu = _cal_float(cal, "jump_mu", 0.0)
        jsig = _cal_float(cal, "jump_sigma", 0.0)
        r = rng.normal(mu, max(sig, 1e-12), n)
        jumps = rng.random(n) < lam
        r = r + jumps * rng.normal(jmu, max(jsig, 1e-12), n)
        return r
    if dgp == "garch":
        mu = _cal_float(cal, "mu", 0.0)
        omega = _cal_float(cal, "omega", 1e-6)
        alpha = _cal_float(cal, "alpha", 0.05)
        beta = _cal_float(cal, "beta", 0.9)
        s2 = max(omega / max(1.0 - alpha - beta, 1e-6), 1e-18)
        r = np.empty(n, dtype=float)
        eps_prev = 0.0
        for t in range(n):
            s2 = max(omega + alpha * (eps_prev**2 if t else s2) + beta * s2, 1e-18)
            eps_t = math.sqrt(s2) * rng.normal()
            r[t] = mu + eps_t
            eps_prev = eps_t
        return r
    mu = _cal_float(cal, "mu", 0.0)
    sig = _cal_float(cal, "sigma", 0.01)
    return np.expm1(rng.normal(mu, max(sig, 1e-12), n))


def dgp_stress(
    values: Any,
    *,
    dgp: str = "gbm",
    kind: str | None = None,
    n_paths: int = 200,
    seed: int = 7,
    backtest_fn: Any = None,
    risk_free_rate: float | None = None,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Replay a series (or backtest) under Monte Carlo draws from a named DGP.

    Default: Sharpe of each simulated return path. If `backtest_fn` is supplied
    it is called as `backtest_fn(data={"close": prices})` on closes rebuilt
    from the simulated returns. Only usable strategy results contribute to
    that distribution. Failed or undefined replays count toward n_failed.
    """
    x = as_series(values)
    name = str(dgp or "gbm").lower()
    if name not in ("ou", "gbm", "jump", "garch"):
        name = "gbm"
    if name == "ou":
        cal = ou_calibrate(x)
        if not cal.get("mean_reverting"):
            raise ValueError("OU calibration is not mean-reverting; refusing to run dgp_stress(dgp='ou').")
    elif name == "jump":
        cal = jump_calibrate(values, kind=kind)
    elif name == "garch":
        cal = garch_calibrate(values, kind=kind)
    else:
        cal = gbm_calibrate(values, kind=kind)
    n = max(int(cal.get("n_obs") or x.size), 2)
    p = max(1, min(int(n_paths), MAX_PATHS))
    rng = np.random.default_rng(int(seed))
    sharpes: list[float] = []
    can_simulate = not (name == "garch" and not cal.get("converged", False))
    if can_simulate:
        for _ in range(p):
            r = _simulate_returns(name, n, cal, rng)
            if backtest_fn is not None:
                px = 100.0 * np.cumprod(1.0 + r)
                try:
                    raw = backtest_fn(data={"close": px.tolist()})
                    series = as_series(raw)
                    s = _sharpe(series, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year)
                except Exception:
                    continue
            else:
                s = _sharpe(r, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year)
            if s is not None and math.isfinite(s):
                sharpes.append(float(s))
    arr = np.asarray(sharpes, dtype=float)
    q = np.quantile(arr, [0.10, 0.50, 0.90]) if arr.size else [None, None, None]
    pos = float(np.mean(arr > 0)) if arr.size else None
    figures = {k: cal[k] for k in cal if k not in ("path_sketch", "vol_path", "var_path", "paths")}
    figures.update(
        {
            "dgp": name,
            **rate_fields(risk_free_rate),
            "periods_per_year": max(int(periods_per_year), 1),
            "n_paths": p,
            "n_trials": p,
            "n_trials_source": "monte_carlo",
            "n_ok": int(arr.size),
            **({"n_failed": p - int(arr.size)} if backtest_fn is not None else {}),
            "sharpe_q10": None if q[0] is None else round(float(q[0]), _RND),
            "sharpe_q50": None if q[1] is None else round(float(q[1]), _RND),
            "sharpe_q90": None if q[2] is None else round(float(q[2]), _RND),
            "frac_positive": None if pos is None else round(pos, _RND),
            "sharpe_hist": histogram(arr),
            "method": name,
        }
    )
    return figures
