"""
signals.py, does a SUPPLIED signal carry information about supplied prices.

Pure deterministic math (no fetch, no LLM, no randomness). Both panels are
caller-supplied and never leave the process: this module learns what a signal
says and what a price did from its arguments and nowhere else.

WHY THIS EXISTS SEPARATELY FROM `validation.py`
    A deflated Sharpe judges a STRATEGY — something with a simulator behind it.
    Most of a modeling week happens long before a simulator exists: a quant has
    a factor and asks whether it predicts anything at all. That question is
    answered with an information coefficient, a quantile spread and a decay
    profile, and making somebody build a backtest to ask it is why the question
    goes unasked.

THE ALIGNMENT IS BY COMMON TAIL, AND THAT IS STATED RATHER THAN HIDDEN
    Series arrive as {symbol: values} with no dates required. Each symbol's
    signal and price series are aligned on their shared tail, and names whose
    series are too short for the horizon are COUNTED AND NAMED, never silently
    dropped — a panel of 40 names is a different measurement from a panel of
    400 with 360 discarded.

NON-OVERLAPPING PERIODS, DELIBERATELY
    Evaluation dates step by the horizon. Overlapping forward windows make
    neighbouring ICs share most of their returns, which inflates the t-stat in
    exactly the direction that flatters — the same failure `n_trials = 1` was.
    Fewer honest periods beat many correlated ones.

THE FIGURES DO NOT JUDGE
    An implausibly high IC is the signature of lookahead — a signal that
    already contains the close it is scored against — but the threshold at
    which a run refuses is the workflow's judgment, held server-side. This
    module measures and reports; it never decides.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .panel import newey_west_tstat
from .series_shapes import series_values
from .trace import record

#: The longest per-period sequence a reading reports, and the longest bounded
#: name list beside it.
#:
#: RAISED 64 -> 512 on 2026-08-08 with the wire cap. This one is easy to miss and
#: silently defeats the others: the core truncates `ic_by_period` HERE, before
#: `StepExecutor` ever buckets it, so leaving this at 64 would have held IC
#: through time at 64 points no matter what `IC_POINTS` said.
MAX_PERIODS = 512
_RND = 6

DEFAULT_HORIZON = 21
DEFAULT_QUANTILES = 5
#: The fewest names a cross-section can rank. Below this a rank correlation is
#: mostly noise about ties.
MIN_NAMES = 8


class PanelShapeError(ValueError):
    """The signal or price panel is not a mapping of symbol -> numeric series."""


def _series(values: Any) -> np.ndarray | None:
    """A numeric 1-D array, or None for anything else. Narrow on purpose —
    guessing at a frame-like object risks reading the wrong column silently.

    A `{date: value}` mapping and `[{date, close}]` rows go through the shared
    reader — the shapes a dated universe arrives in, and the prices side of a
    signal evaluation is exactly one of those. They used to read as None here,
    so a dated universe scored zero usable names while profiling clean."""
    if isinstance(values, dict) or (
        isinstance(values, (list, tuple)) and len(values) and isinstance(values[0], dict)
    ):
        arr = series_values(values)[0]
        return arr if arr.ndim == 1 and arr.size else None
    if isinstance(values, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            return None
        return arr if arr.ndim == 1 and arr.size else None
    return None


def _series_with_dates(values: Any) -> tuple[np.ndarray | None, list[str] | None]:
    if isinstance(values, dict) or (
        isinstance(values, (list, tuple)) and len(values) and isinstance(values[0], dict)
    ):
        arr, dates = series_values(values)
        return (arr, dates) if (arr.ndim == 1 and arr.size) else (None, None)
    if isinstance(values, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            return None, None
        return (arr, None) if (arr.ndim == 1 and arr.size) else (None, None)
    return None, None


def _tail_panel(
    signal: dict, prices: dict, *, need: int
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Symbols present in BOTH panels, aligned on shared dates when dated else shared tail.

    Returns (S, P, names, skipped): S and P are [T x N], and `skipped` names
    every symbol that could not be used — absent from one panel, non-numeric,
    or shorter than `need`.
    """
    if not isinstance(signal, dict) or not isinstance(prices, dict):
        raise PanelShapeError(
            "signal and prices are each {symbol: values} — a mapping per panel, the same symbols in both."
        )
    usable_dated: list[tuple[str, dict[str, float], dict[str, float]]] = []
    usable_undated: list[tuple[str, np.ndarray, np.ndarray]] = []
    skipped: list[str] = []
    for name in sorted(set(map(str, signal)) | set(map(str, prices))):
        s, s_dates = _series_with_dates(signal.get(name))
        p, p_dates = _series_with_dates(prices.get(name))
        if s is None or p is None or len(s) < need or len(p) < need:
            skipped.append(name)
            continue
        if s_dates is not None and p_dates is not None and len(s_dates) == len(s) and len(p_dates) == len(p):
            s_map = dict(zip(s_dates, s.tolist(), strict=True))
            p_map = dict(zip(p_dates, p.tolist(), strict=True))
            shared = set(s_map) & set(p_map)
            if len(shared) < need:
                skipped.append(name)
                continue
            usable_dated.append((name, s_map, p_map))
        else:
            usable_undated.append((name, s, p))

    if usable_dated and not usable_undated:
        # Intersect dates across all dated symbols so cross-sections align on exact calendar dates.
        common_dates = sorted(set.intersection(*(set(sm) & set(pm) for _, sm, pm in usable_dated)))
        if len(common_dates) >= need:
            names = [name for name, _, _ in usable_dated]
            S = np.column_stack([[sm[d] for d in common_dates] for _, sm, _ in usable_dated]).astype(float)
            P = np.column_stack([[pm[d] for d in common_dates] for _, _, pm in usable_dated]).astype(float)
            return S, P, names, skipped
        # If one outlier symbol destroyed the global date intersection, fall back to
        # aligning each symbol on its own (s_dates & p_dates) intersection and tail-aligning.
        for name, sm, pm in usable_dated:
            ds = sorted(set(sm) & set(pm))
            usable_undated.append(
                (
                    name,
                    np.asarray([sm[d] for d in ds], dtype=float),
                    np.asarray([pm[d] for d in ds], dtype=float),
                )
            )
    elif usable_dated:
        for name, sm, pm in usable_dated:
            ds = sorted(set(sm) & set(pm))
            usable_undated.append(
                (
                    name,
                    np.asarray([sm[d] for d in ds], dtype=float),
                    np.asarray([pm[d] for d in ds], dtype=float),
                )
            )

    if not usable_undated:
        return np.empty((0, 0)), np.empty((0, 0)), [], skipped

    usable_undated.sort(key=lambda item: item[0])
    depth = min(min(len(s), len(p)) for _, s, p in usable_undated)
    names = [name for name, _, _ in usable_undated]
    S = np.column_stack([s[-depth:] for _, s, _ in usable_undated])
    P = np.column_stack([p[-depth:] for _, _, p in usable_undated])
    return S, P, names, skipped


def _rank(values: np.ndarray) -> np.ndarray:
    return np.asarray(rankdata(values, method="average"), dtype=float) - 1.0


def _cross_ic(signal_row: np.ndarray, fwd_row: np.ndarray) -> float | None:
    """Spearman rank correlation of one cross-section, or None when degenerate."""
    ok = np.isfinite(signal_row) & np.isfinite(fwd_row)
    if int(ok.sum()) < MIN_NAMES:
        return None
    s, f = signal_row[ok], fwd_row[ok]
    if np.ptp(s) == 0 or np.ptp(f) == 0:
        # A constant column has no ranking to correlate. None, not zero: zero
        # is a measurement and this is the absence of one.
        return None
    rs, rf = _rank(s), _rank(f)
    denom = float(np.std(rs) * np.std(rf))
    if denom == 0:
        return None
    return float(np.mean((rs - rs.mean()) * (rf - rf.mean())) / denom)


def _forward(P: np.ndarray, t: int, horizon: int) -> np.ndarray:
    start, end = P[t], P[t + horizon]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(start != 0, end / start - 1.0, np.nan)
    return out


def _cross_pearson(signal_row: np.ndarray, fwd_row: np.ndarray) -> float | None:
    """Pearson correlation of one cross-section, or None when degenerate."""
    ok = np.isfinite(signal_row) & np.isfinite(fwd_row)
    if int(ok.sum()) < MIN_NAMES:
        return None
    s, f = signal_row[ok], fwd_row[ok]
    if np.ptp(s) == 0 or np.ptp(f) == 0:
        return None
    denom = float(np.std(s) * np.std(f))
    if denom == 0:
        return None
    return float(np.mean((s - s.mean()) * (f - f.mean())) / denom)


def _period_ics(S: np.ndarray, P: np.ndarray, horizon: int) -> list[float]:
    """One IC per NON-OVERLAPPING horizon window, oldest first."""
    depth = S.shape[0]
    ics: list[float] = []
    for t in range(0, depth - horizon, horizon):
        ic = _cross_ic(S[t], _forward(P, t, horizon))
        if ic is not None:
            ics.append(ic)
    return ics


def _period_ics_pearson(S: np.ndarray, P: np.ndarray, horizon: int) -> list[float]:
    depth = S.shape[0]
    ics: list[float] = []
    for t in range(0, depth - horizon, horizon):
        ic = _cross_pearson(S[t], _forward(P, t, horizon))
        if ic is not None:
            ics.append(ic)
    return ics


def information_coefficient(signal: dict, prices: dict, *, horizon: int = DEFAULT_HORIZON) -> dict:
    """Does the signal's cross-sectional ranking predict forward returns?

    Args:
        signal: {symbol: values}, one signal reading per period per name.
        prices: {symbol: closes}, the same symbols.
        horizon: forward-return window in periods. Evaluation steps by this, so
            the ICs are non-overlapping.

    Returns:
        mean_ic, ic_t_stat, n_periods, ic_by_period (capped at MAX_PERIODS,
        most recent kept), n_names, n_skipped, skipped (named, bounded), and
        the horizon — everything a reader needs to know what the number is.
        `mean_ic` is None when nothing could be measured, never 0.
    """
    horizon = max(1, int(horizon))
    S, P, names, skipped = _tail_panel(signal, prices, need=horizon + 1)
    ics = _period_ics(S, P, horizon) if names else []

    mean_ic: float | None = None
    t_stat: float | None = None
    if ics:
        arr = np.asarray(ics)
        mean_ic = round(float(arr.mean()), _RND)
        if len(ics) > 1 and float(arr.std(ddof=1)) > 0:
            t_stat = round(float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(ics)))), _RND)

    result = {
        "mean_ic": mean_ic,
        "ic_t_stat": t_stat,
        "n_periods": len(ics),
        "ic_by_period": [round(v, _RND) for v in ics[-MAX_PERIODS:]],
        "n_names": len(names),
        "n_skipped": len(skipped),
        "skipped": skipped[:MAX_PERIODS],
        "horizon": horizon,
    }
    record(
        "mean_ic",
        "mean Spearman rank correlation of the signal with non-overlapping forward returns",
        inputs={"horizon": horizon, "n_periods": len(ics), "n_names": len(names)},
        series={"ic_by_period": ics},
        result=mean_ic,
    )
    return result


def signal_icir(
    signal: dict | list[float] | np.ndarray,
    prices: dict | None = None,
    *,
    horizon: int = DEFAULT_HORIZON,
    method: str = "spearman",
    periods_per_year: int = 252,
) -> dict:
    """Information coefficient, per-period ICIR, annualized ICIR, and t-stats.

    Per-period ``icir = mean(IC) / std(IC)`` and
    ``icir_annualized = icir * sqrt(periods_per_year / horizon)``, on the SAME
    non-overlapping dates ``information_coefficient`` uses. ``ic_t_stat`` is
    ``mean(IC) / (std(IC) / sqrt(n_periods))``.

    Also accepts a 1-D sequence of period ICs as ``signal`` when ``prices`` is omitted.
    """
    horizon = max(1, int(horizon))
    ppy = max(1, int(periods_per_year))
    method = str(method or "spearman").lower()
    if method not in ("spearman", "pearson"):
        raise PanelShapeError("method is 'spearman' or 'pearson'.")
    if prices is None and not isinstance(signal, dict):
        raw_ic = np.asarray(signal, dtype=float).reshape(-1)
        ics = [float(v) for v in raw_ic if np.isfinite(v)]
        names: list[str] = []
        skipped: list[str] = []
    else:
        if not isinstance(signal, dict) or not isinstance(prices, dict):
            raise PanelShapeError("signal_icir needs (signal: dict, prices: dict) or a 1-D IC series.")
        S, P, names, skipped = _tail_panel(signal, prices, need=horizon + 1)
        if names:
            ics = _period_ics_pearson(S, P, horizon) if method == "pearson" else _period_ics(S, P, horizon)
        else:
            ics = []

    mean_ic: float | None = None
    t_stat: float | None = None
    t_stat_nw: float | None = None
    icir: float | None = None
    icir_annualized: float | None = None
    if ics:
        arr = np.asarray(ics, dtype=float)
        mean_ic = round(float(arr.mean()), _RND)
        if len(ics) > 1 and float(arr.std(ddof=1)) > 0:
            sd = float(arr.std(ddof=1))
            raw_icir = float(arr.mean() / sd)
            icir = round(raw_icir, _RND)
            icir_annualized = round(raw_icir * np.sqrt(ppy / horizon), _RND)
            t_stat = round(float(arr.mean() / (sd / np.sqrt(len(ics)))), _RND)
        nw_lags = max(1, int(math.floor(4.0 * (len(ics) / 100.0) ** (2.0 / 9.0))))
        nw = newey_west_tstat(arr, lags=nw_lags)
        t_stat_nw = None if nw is None else round(float(nw), _RND)

    return {
        "mean_ic": mean_ic,
        "icir": icir,
        "icir_annualized": icir_annualized,
        "ic_t_stat": t_stat,
        "ic_t_stat_nw": t_stat_nw,
        "n_periods": len(ics),
        "ic_by_period": [round(v, _RND) for v in ics[-MAX_PERIODS:]],
        "n_names": len(names),
        "n_skipped": len(skipped),
        "skipped": skipped[:MAX_PERIODS],
        "horizon": horizon,
        "periods_per_year": ppy,
        "method": method,
    }


def quantile_returns(
    signal: dict,
    prices: dict,
    *,
    horizon: int = DEFAULT_HORIZON,
    quantiles: int = DEFAULT_QUANTILES,
) -> dict:
    """Mean forward return per signal quantile, and the top-minus-bottom spread.

    The spread is the tradeable statement an IC only implies: what buying the
    top bucket against the bottom one earned per period, in percent. Reported
    per-period rather than annualised — annualising a 21-day spread invites
    compounding assumptions this function has no business making.
    """
    horizon = max(1, int(horizon))
    quantiles = max(2, min(int(quantiles), 10))
    S, P, names, skipped = _tail_panel(signal, prices, need=horizon + 1)

    sums = np.zeros(quantiles)
    counts = np.zeros(quantiles, dtype=int)
    n_periods = 0
    if names:
        depth = S.shape[0]
        for t in range(0, depth - horizon, horizon):
            fwd = _forward(P, t, horizon)
            ok = np.isfinite(S[t]) & np.isfinite(fwd)
            if int(ok.sum()) < max(MIN_NAMES, quantiles):
                continue
            s, f = S[t][ok], fwd[ok]
            if np.ptp(s) == 0:
                continue
            bucket = np.minimum((_rank(s) / len(s) * quantiles).astype(int), quantiles - 1)
            for q in range(quantiles):
                members = f[bucket == q]
                if members.size:
                    sums[q] += float(members.mean())
                    counts[q] += 1
            n_periods += 1

    means = [round(float(sums[q] / counts[q]) * 100.0, _RND) if counts[q] else None for q in range(quantiles)]
    spread: float | None = None
    if means[0] is not None and means[-1] is not None:
        spread = round(means[-1] - means[0], _RND)

    result = {
        "quantile_mean_pct": means,
        "spread_pct": spread,
        "n_periods": n_periods,
        "quantiles": quantiles,
        "horizon": horizon,
        "n_names": len(names),
        "n_skipped": len(skipped),
    }
    record(
        "quantile_spread",
        "mean forward return of the top quantile minus the bottom, in percent",
        inputs={"horizon": horizon, "quantiles": quantiles, "n_periods": n_periods},
        series={"quantile_mean_pct": [v if v is not None else float("nan") for v in means]},
        result=spread,
    )
    return result


def signal_decay(signal: dict, prices: dict, *, horizons: tuple[int, ...] = (1, 5, 21, 63)) -> dict:
    """The IC at several horizons: how long the information lasts.

    A signal that only works at one day is a different instrument from one
    that holds for a quarter, and sizing or turnover decisions read straight
    off this shape. Horizons the data cannot support report None, never 0.
    """
    cleaned = sorted({max(1, int(h)) for h in horizons})
    out: list[float | None] = []
    for h in cleaned:
        reading = information_coefficient(signal, prices, horizon=h)
        out.append(reading["mean_ic"])

    half_life: float | None = None
    first = out[0] if out else None
    if first is not None and first != 0:
        for h, ic in zip(cleaned[1:], out[1:], strict=True):
            if ic is not None and abs(ic) <= abs(first) / 2.0:
                half_life = float(h)
                break

    result = {
        "horizons": list(cleaned),
        "ic_at_horizon": out,
        "half_life_periods": half_life,
    }
    record(
        "signal_half_life",
        "first horizon whose |IC| is at most half the one-step |IC|",
        inputs={"horizons": len(cleaned)},
        series={"ic_at_horizon": [v if v is not None else float("nan") for v in out]},
        result=half_life,
    )
    return result


__all__ = [
    "information_coefficient",
    "signal_icir",
    "quantile_returns",
    "signal_decay",
    "PanelShapeError",
    "MIN_NAMES",
    "MAX_PERIODS",
]
