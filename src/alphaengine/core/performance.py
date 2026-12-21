"""
Performance, risk-adjusted metrics over a supplied return stream.

Pure math, no data layer, no download. An omitted cash rate is the pinned
H.15 3-month Treasury constant maturity in ``core.rates``, not a fetch and
not zero. Pass ``risk_free_rate`` to use another print. Pass ``0`` only when
the study is genuinely excess of zero.

Sharpe, Sortino, Calmar, max drawdown, total/annualized return, VaR/CVaR(95),
and alpha/beta/information-ratio when a benchmark return series is supplied.
Loss metrics (max_drawdown, var, cvar) are reported as POSITIVE magnitudes in
both decimal and percent; the sign convention is documented per field.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .._version import current_engine_version
from .conventions import (
    build_annualization_spec,
    build_costs_model_spec,
    build_risk_free_spec,
)
from .rates import cash_rate, rate_fields
from .trace import record
from .validation import VOL_FLOOR, _as_1d_float

_PPY = 252  # trading periods per year


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def wealth_from_returns(returns: np.ndarray) -> np.ndarray:
    """Unit capital, then each compounded return.

    A path built as ``cumprod(1 + r)`` starts at the first return, so a loss
    on bar one is not a drawdown. The leading 1 is the capital the returns
    were applied to. A dollar equity curve the caller already marked is not
    passed through here.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return arr
    return np.concatenate((np.array([1.0]), np.cumprod(1.0 + arr)))


def performance_report(
    returns: ArrayLike | Sequence[float],
    *,
    equity_curve: ArrayLike | Sequence[float] | None = None,
    benchmark_returns: ArrayLike | Sequence[float] | None = None,
    risk_free_rate: float | None = None,
    periods_per_year: int = _PPY,
) -> dict[str, Any]:
    """Risk-adjusted performance metrics for a daily return series (decimals).

    `risk_free_rate` is ANNUAL. Omitted, it is the pinned H.15 3-month
    Treasury (see ``core.rates``). The engine does not fetch a rate. Loss
    metrics are positive magnitudes.
    """
    arr = _as_1d_float(returns)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 30:
        return {
            "error": "need >= 30 observations",
            "n_obs": int(n),
            "engine_version": current_engine_version(),
        }

    ppy = max(int(periods_per_year), 1)
    annual, _, _ = cash_rate(risk_free_rate)
    rf_per = annual / ppy
    excess = arr - rf_per
    sd = float(arr.std(ddof=1))

    sharpe = float(excess.mean() / sd) if (math.isfinite(sd) and sd >= VOL_FLOOR) else 0.0
    sharpe_ann = sharpe * math.sqrt(ppy)

    # Downside deviation is the TARGET SEMIDEVIATION: RMS of below-target
    # excess around the target (0), averaged over ALL N, not the std of the
    # negative subset (which measures spread around the negatives' own mean).
    downside = np.minimum(excess, 0.0)
    dsd = float(np.sqrt(np.mean(downside**2))) if np.count_nonzero(downside) else 0.0
    sortino_ann = (float(excess.mean()) / dsd) * math.sqrt(ppy) if dsd >= VOL_FLOOR else 0.0

    # Drawdown reads a marked account when one was supplied. Otherwise the
    # path is built from unit capital. Total return always comes from the
    # return product: a dollar curve's last mark minus one is not a return.
    eq_arr = _as_1d_float(equity_curve)
    eq = eq_arr if eq_arr.size > 0 else wealth_from_returns(arr)
    peak = np.maximum.accumulate(eq)
    drawdown = eq / np.maximum(peak, 1e-18) - 1.0
    max_dd = float(drawdown.min()) if drawdown.size else 0.0

    total_return = float(np.prod(1.0 + arr) - 1.0) if n else 0.0
    ann_return = float((1.0 + total_return) ** (ppy / n) - 1.0) if total_return > -1 else -1.0
    calmar = float(ann_return / abs(max_dd)) if max_dd < 0 else 0.0

    cut = float(np.percentile(arr, 5))
    var95 = max(0.0, -cut)
    tail = arr[arr <= cut]
    cvar95 = max(0.0, -float(tail.mean())) if tail.size else var95

    out: dict[str, Any] = {
        "engine_version": current_engine_version(),
        "n_obs": int(n),
        "sharpe_ratio": _clean(round(sharpe, 4)),  # per-period
        "sharpe_annualized": _clean(round(sharpe_ann, 4)),
        "sortino_ratio": _clean(round(sortino_ann, 4)),  # annualized
        "calmar_ratio": _clean(round(calmar, 4)),
        "max_drawdown_pct": _clean(round(abs(max_dd) * 100, 2)),  # positive magnitude
        "total_return_pct": _clean(round(total_return * 100, 2)),
        "annualized_return_pct": _clean(round(ann_return * 100, 2)),
        "var_95": _clean(round(var95, 4)),  # positive daily loss fraction
        "cvar_95": _clean(round(cvar95, 4)),
        "volatility_annualized_pct": _clean(round(sd * math.sqrt(ppy) * 100, 2)),
        **rate_fields(risk_free_rate),
        "periods_per_year": ppy,
        "return_annualization": "geometric",
        "alpha_annualization": "arithmetic",
        "annualization": build_annualization_spec(ppy),
        "risk_free": build_risk_free_spec(risk_free_rate, ppy),
        "costs_model": build_costs_model_spec(mode="pre_netted_returns"),
    }

    b = _as_1d_float(benchmark_returns)
    if b.size > 0:
        m = min(len(b), n)
        if m >= 30:
            a2, b2 = arr[-m:] - rf_per, b[-m:] - rf_per
            var_b = float(np.var(b2, ddof=1))
            beta = float(np.cov(a2, b2, ddof=1)[0, 1] / var_b) if var_b > 0 else 0.0
            alpha_per = float(a2.mean() - beta * b2.mean())
            active = arr[-m:] - b[-m:]
            te = float(active.std(ddof=1))
            ir = (float(active.mean()) / te) * math.sqrt(ppy) if te >= VOL_FLOOR else 0.0
            out["beta"] = _clean(round(beta, 4))
            out["alpha_annualized_pct"] = _clean(round(alpha_per * ppy * 100, 2))
            out["information_ratio"] = _clean(round(ir, 4))

    shared = {"n_obs": int(n), "risk_free_rate": annual, "periods_per_year": ppy}
    record(
        "sharpe_annualized",
        "mean(r - rf/ppy) / std(r, ddof=1) * sqrt(ppy)",
        inputs=shared,
        series={"returns": arr},
        result=out["sharpe_annualized"],
    )
    record(
        "sortino_ratio",
        "mean(excess) / sqrt(mean(min(excess, 0)^2)) * sqrt(ppy)",
        inputs=shared,
        series={"returns": arr, "downside": downside},
        result=out["sortino_ratio"],
    )
    record(
        "calmar_ratio",
        "annualized_return / abs(max_drawdown)",
        inputs=shared,
        series={"equity": eq},
        result=out["calmar_ratio"],
    )
    record(
        "max_drawdown_pct",
        "min(equity/cummax(equity) - 1), reported as a positive percent",
        inputs=shared,
        series={"equity": eq, "drawdown": drawdown},
        result=out["max_drawdown_pct"],
    )
    record(
        "annualized_return_pct",
        "(1 + total_return) ** (ppy / n) - 1",
        inputs=shared,
        series={"equity": eq},
        result=out["annualized_return_pct"],
    )
    return out
