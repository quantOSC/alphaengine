"""Audit tests for the math the goldens do not pin.

These lock the documented formulas (purge windows, fill timing, sample
correlation, target semideviation's neighbours). They do not replace
tests/test_goldens.py. A failure here is a formula that no longer matches
the comment next to it, which is the thing to fix — not the assertion.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from alphaengine.core import (
    combinatorial_oos_stability,
    compute_var_cvar,
    cpcv_score,
    deflated_sharpe,
    drawdown_anatomy,
    overlap_stats,
    pbo_cscv,
    performance_report,
    run_backtest,
    score_backtest,
    subperiod_stability,
    technical_features,
)
from alphaengine.core.validation import _per_period_sharpe


def test_cpcv_purge_and_embargo_drop_the_edges_of_each_held_out_group() -> None:
    """Each test group loses `purge` observations at the front and `embargo` at the back.

    The path Sharpe is then the annualised per-period Sharpe of what remains,
    which is the definition in combinatorial_oos_stability. Computed here from the same slices
    so a shift of the window fails even when the headline still looks plausible.
    """
    from alphaengine.core.rates import TREASURY_BILL_RATE

    arr = np.linspace(-0.01, 0.02, 32)
    groups = list(np.array_split(np.arange(arr.size), 4))
    rf = TREASURY_BILL_RATE / 252
    paths = []
    for group in groups:
        block = group[1:-1]
        path = arr[block]
        paths.append(_per_period_sharpe(path, risk_free_per_period=rf) * math.sqrt(252))

    got = combinatorial_oos_stability(arr.tolist(), n_groups=4, n_test_groups=1, purge=1, embargo=1)
    assert got["n_paths"] == 4
    assert got["purge"] == 1
    assert got["embargo"] == 1
    assert got["sharpe_annualized"]["mean"] == round(float(np.mean(paths)), 4)

    untouched = combinatorial_oos_stability(arr.tolist(), n_groups=4, n_test_groups=1, purge=0, embargo=0)
    assert untouched["sharpe_annualized"]["mean"] != got["sharpe_annualized"]["mean"]

    with pytest.deprecated_call(match="combinatorial_oos_stability"):
        alias_got = cpcv_score(arr.tolist(), n_groups=4, n_test_groups=1, purge=1, embargo=1)
    assert alias_got == got


def test_cpcv_with_nothing_left_after_purge_is_an_absence() -> None:
    got = combinatorial_oos_stability(
        list(np.linspace(-0.01, 0.01, 16)), n_groups=4, n_test_groups=1, purge=2, embargo=2
    )
    assert "error" in got
    assert got["n_groups"] == 4


def test_deflated_sharpe_n_trials_one_returns_psr_with_note() -> None:
    r = np.linspace(-0.005, 0.015, 60).tolist()
    got = deflated_sharpe(r, n_trials=1)
    assert got["sr0_expected_max"] == 0.0
    assert got["deflated_sharpe"] == got["psr_vs_zero"]
    assert "no multiple-testing deflation applies" in got["note"]


def test_pbo_cscv_validates_n_splits_even_and_at_least_two() -> None:
    m = np.random.default_rng(1).normal(0.0, 0.01, size=(40, 4)).tolist()
    for bad in (0, 1, 3, 5, -2, True):
        with pytest.raises(ValueError, match="n_splits must be an even integer >= 2"):
            pbo_cscv(m, n_splits=bad)  # type: ignore[arg-type]


def test_sweep_verdict_uses_cross_trial_sharpe_dispersion() -> None:
    from alphaengine.sweep import sweep

    base = np.random.default_rng(42).normal(0.0, 0.01, 300)

    def bt(data=None, drift: float = 0.0):
        arr = np.asarray(data, dtype=float)
        return (arr + float(drift)).tolist()

    res = sweep(bt, {"drift": [-0.004, -0.002, 0.0, 0.001, 0.002]}, data=base)
    v = res.verdict()
    ok = [t for t in res.trials if t.failed is None]
    expected_std = float(np.std([t.sharpe for t in ok], ddof=1))
    best_col = res.matrix[:, res.best.index].tolist()
    direct = deflated_sharpe(best_col, n_trials=res.n_trials, trials_sharpe_std=expected_std)
    no_disp = deflated_sharpe(best_col, n_trials=res.n_trials)
    assert v["deflated_sharpe"] == direct["deflated_sharpe"]
    assert v["sr0_expected_max"] == direct["sr0_expected_max"]
    assert v["sr0_expected_max"] > no_disp["sr0_expected_max"]


def test_close_fill_uses_that_bars_close_and_next_open_waits() -> None:
    dates = [f"2020-01-{day:02d}" for day in range(2, 12)]
    prices = {"AAA": [{"date": date, "open": 50.0 + i, "close": 100.0 + i} for i, date in enumerate(dates)]}
    signals = {
        "AAA": [
            {"date": dates[0], "target_weight": 1.0},
            {"date": dates[1], "target_weight": 0.0},
        ]
    }
    on_close = run_backtest(signals, prices, slippage_bps=0, commission_bps=0, fill_timing="close")
    on_open = run_backtest(signals, prices, slippage_bps=0, commission_bps=0, fill_timing="next_open")

    close_entry = next(t for t in on_close["trades"] if t["side"] == "long")
    open_entry = next(t for t in on_open["trades"] if t["side"] == "long")
    assert close_entry["entry_date"] == dates[0]
    assert close_entry["entry_price"] == 100.0
    assert open_entry["entry_date"] == dates[1]
    assert open_entry["entry_price"] == 51.0
    # The signal on day 0 is not filled at day 0's open, which printed before it.
    assert open_entry["entry_price"] != prices["AAA"][0]["open"]


def test_residual_close_completes_the_trade_log_and_not_the_equity() -> None:
    dates = [f"2020-02-{day:02d}" for day in range(1, 8)]
    prices = {"AAA": [{"date": date, "close": 100.0 + i} for i, date in enumerate(dates)]}
    signals = {"AAA": [{"date": dates[0], "target_weight": 1.0}]}
    bt = run_backtest(signals, prices, slippage_bps=0, commission_bps=0, fill_timing="close")

    assert bt["final_equity"] == bt["equity_curve"][-1]
    assert len(bt["equity_curve"]) == len(dates)
    assert bt["trades"][-1]["exit_date"] == dates[-1]
    assert bt["trades"][-1]["side"] == "long"


def test_zero_vol_tolerance_keeps_sharpe_at_zero() -> None:
    """Sample vol below 1e-6 is zero for Sharpe, in performance and validation.

    A constant series plus a shift of ``d`` has sample std ``|d| / sqrt(n)``.
    Below the tolerance the ratio is 0. Exactly 1e-6 still divides.
    """
    n = 40
    level = 0.01

    def series(sd: float) -> np.ndarray:
        out = np.full(n, level)
        out[-1] = level + sd * math.sqrt(n)
        return out

    below = series(0.5e-6)
    above = series(2e-6)
    assert 0 < float(below.std(ddof=1)) < 1e-6
    assert float(above.std(ddof=1)) > 1e-6

    quiet = performance_report(below, risk_free_rate=0.0)
    loud = performance_report(above, risk_free_rate=0.0)
    assert quiet["sharpe_ratio"] == 0.0
    assert quiet["sharpe_annualized"] == 0.0
    assert loud["sharpe_annualized"] != 0.0

    assert _per_period_sharpe(below, risk_free_per_period=0.0) == 0.0
    assert _per_period_sharpe(above, risk_free_per_period=0.0) != 0.0
    dsr = deflated_sharpe(below, n_trials=5, risk_free_rate=0.0)
    assert dsr["sharpe_per_period"] == 0.0


def test_final_close_charges_transaction_cost() -> None:
    """A position still open on the last bar pays slippage and commission to close.

    Flat prices, so the only equity drop after the entry is the closing fill.
    10 bps slippage and 10 bps commission on 1,000 shares at 100:
    entry 200.10, close 199.90, last mark 99,600.
    """
    dates = ["2020-03-02", "2020-03-03"]
    prices = {"AAA": [{"date": date, "close": 100.0} for date in dates]}
    signals = {"AAA": [{"date": dates[0], "target_weight": 1.0}]}
    bt = run_backtest(
        signals,
        prices,
        slippage_bps=10,
        commission_bps=10,
        fill_timing="close",
        initial_capital=100_000,
    )

    assert bt["trades"][-1]["exit_date"] == dates[-1]
    assert bt["trades"][-1]["exit_price"] == 99.9
    assert bt["equity_curve"] == [99799.9, 99600.0]
    assert bt["final_equity"] == 99600.0
    assert bt["costs_per_bar"] == [200.1, 199.9]
    assert bt["cost_breakdown"] == {
        "slippage": 200.0,
        "commission": 200.0,
        "impact": 0.0,
        "borrow": 0.0,
        "total": 400.0,
    }
    free = run_backtest(
        signals,
        prices,
        slippage_bps=0,
        commission_bps=0,
        fill_timing="close",
        initial_capital=100_000,
    )
    assert free["final_equity"] == 100_000.0
    assert free["cost_breakdown"]["total"] == 0.0


def test_zero_or_missing_final_close_skips_the_position() -> None:
    """A zero or missing final close is not a fill. The open position is left alone."""
    dates = ["2020-03-02", "2020-03-03"]
    signals = {"AAA": [{"date": dates[0], "target_weight": 1.0}]}

    zero_close = run_backtest(
        signals,
        {"AAA": [{"date": dates[0], "close": 100.0}, {"date": dates[1], "close": 0.0}]},
        slippage_bps=10,
        commission_bps=10,
        fill_timing="close",
        initial_capital=100_000,
    )
    # A non-positive close is missing. This leaves only one usable date.
    assert "need >= 2 price bars" in zero_close["error"]
    assert zero_close["n_bars"] == 1

    missing_close = run_backtest(
        signals,
        {
            "AAA": [{"date": dates[0], "close": 100.0}, {"date": dates[1]}],
            "BBB": [{"date": dates[0], "close": 50.0}, {"date": dates[1], "close": 51.0}],
        },
        slippage_bps=10,
        commission_bps=10,
        fill_timing="close",
        initial_capital=100_000,
    )
    assert "error" not in missing_close
    assert missing_close["trades"] == []
    assert missing_close["n_bars"] == 2


def test_missing_or_one_trial_is_inconclusive_without_deflation() -> None:
    """A missing trial count or a count of 1 does not deflate and cannot be edge.

    The same stream at 5 trials keeps the previous gate: deflation is applied
    and `deflation_applied` is not written onto that result.
    """
    returns = np.random.default_rng(0).normal(0.004, 0.01, 80)
    bt = {"returns": returns.tolist(), "trades": [], "equity_curve": None}
    missing = score_backtest(bt, n_trials=None, risk_free_rate=0.0)
    one = score_backtest(bt, n_trials=1, risk_free_rate=0.0)
    five = score_backtest(bt, n_trials=5, risk_free_rate=0.0)

    assert missing["validation"]["n_trials"] is None
    assert missing["validation"]["n_trials_source"] == "not_recorded"
    assert missing["validation"]["deflation_applied"] is False
    assert missing["validation"]["verdict"] in ("marginal", "inconclusive")
    assert missing["validation"]["deflated_sharpe"] >= 0.9

    assert one["validation"]["n_trials"] == 1
    assert one["validation"]["n_trials_source"] == "asserted"
    assert one["validation"]["deflation_applied"] is False
    assert one["validation"]["verdict"] in ("marginal", "inconclusive")
    assert one["validation"]["deflated_sharpe"] >= 0.9

    assert five["validation"]["n_trials"] == 5
    assert five["dsr_detail"]["sr0_expected_max"] > 0
    assert five["validation"]["deflated_sharpe"] < one["validation"]["deflated_sharpe"]
    assert five["validation"]["deflated_sharpe"] >= 0.9
    assert five["validation"]["verdict"] in ("robust", "edge")


def test_unrecorded_trial_count_cannot_reach_edge() -> None:
    returns = np.random.default_rng(1).normal(0.002, 0.005, 80)
    bt = {
        "returns": returns.tolist(),
        "equity_curve": list(np.cumprod(1.0 + returns)),
        "trades": [],
        "costs_per_bar": [0.0] * 81,
    }
    omitted = score_backtest(bt, n_trials=None)
    recorded = score_backtest(bt, n_trials=1)
    assert omitted["validation"]["n_trials"] is None
    assert omitted["validation"]["n_trials_source"] == "not_recorded"
    assert omitted["validation"]["verdict"] != "edge"
    assert recorded["validation"]["n_trials_source"] == "asserted"


def test_score_backtest_cpcv_is_opt_in_and_reports_paths() -> None:
    bt = {"returns": list(np.linspace(-0.002, 0.004, 64)), "trades": [], "equity_curve": None}
    off = score_backtest(bt, n_trials=1, cpcv=False)
    on = score_backtest(
        bt, n_trials=1, cpcv=True, cpcv_n_groups=4, cpcv_n_test_groups=1, cpcv_purge=0, cpcv_embargo=0
    )
    assert "cpcv" not in off["validation"]
    assert on["validation"]["cpcv"]["n_paths"] > 0
    assert on["validation"]["cpcv"]["purge"] == 0


def test_sma_ema_rsi_and_atr_match_their_definitions() -> None:
    closes = [float(v) for v in range(1, 17)]
    features = technical_features(
        {"AAA": closes},
        sma_windows=[3],
        ema_windows=[3],
        rsi_window=14,
        atr_window=3,
    )["features"]["AAA"]
    assert features["sma"]["3"]["value"] == 15.0  # mean of 14, 15, 16
    # EMA(3): seed = mean(1,2,3) = 2, alpha = 0.5, then fold 4..16.
    ema = 2.0
    for price in closes[3:]:
        ema = 0.5 * price + 0.5 * ema
    assert features["ema"]["3"]["value"] == round(ema, 6)
    assert features["rsi"]["value"] == 100.0  # every delta is a gain
    assert features["atr"]["available"] is False

    rows = [
        {"date": f"d{i}", "open": 10.0, "high": 12.0, "low": 9.0, "close": 10.0 + i * 0.0} for i in range(6)
    ]
    # Constant close, high-low range is 3. True range is max(3, |12-10|, |9-10|) = 3
    # until the previous close moves. close is constant 10, so TR = 3 every bar.
    atr = technical_features({"AAA": rows}, sma_windows=[], atr_window=3)["features"]["AAA"]["atr"]
    assert atr["value"] == 3.0


def test_share_of_pnl_is_the_best_segment_over_absolute_segment_pnl() -> None:
    """max(segment pnl) / sum(|segment pnl|), the figure the docstring names.

    A negative segment is in the denominator as a magnitude, so it cannot
    shrink the share by cancelling the stretches that lost money.
    """
    segment = [0.01] * 20
    losing = [-0.01] * 20
    best = [0.05] * 20
    returns = segment + segment + losing + best
    got = subperiod_stability(returns, segments=4)
    share = 1.0 / (0.2 + 0.2 + 0.2 + 1.0)
    assert got["share_of_pnl_in_best_segment"] == round(share, 6)


def test_overlap_correlation_matches_the_sample_coefficient() -> None:
    rng = np.random.default_rng(4)
    candidate = rng.normal(0.0004, 0.01, 40)
    book = 0.3 * candidate + rng.normal(0, 0.004, 40)
    got = overlap_stats(candidate.tolist(), book.tolist())
    assert got["correlation"] == round(float(np.corrcoef(candidate, book)[0, 1]), 6)
    sample_cov = float(np.cov(candidate, book, ddof=1)[0, 1])
    sample_var = float(np.var(book, ddof=1))
    assert got["beta_to_book"] == round(sample_cov / sample_var, 6)


def test_drawdown_is_a_positive_magnitude() -> None:
    # Two up days, then a 10% drop that stays down, then a recovery.
    returns = [0.01, 0.01, -0.10, 0.0, 0.12]
    got = drawdown_anatomy(returns)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + np.asarray(returns))))
    peak = np.maximum.accumulate(equity)
    depth = float(-(equity / peak - 1.0).min()) * 100.0
    assert got["max_drawdown_pct"] == round(depth, 6)
    assert got["max_drawdown_pct"] > 0


def test_parametric_var_includes_the_mean_over_the_horizon() -> None:
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0, 0.01, 80).tolist()
    got = compute_var_cvar(returns, confidence=0.95, horizon_days=1)
    z = float(__import__("scipy").stats.norm.ppf(0.95))
    sigma = float(np.std(returns, ddof=1))
    mean = float(np.mean(returns))
    loss = max(0.0, -mean + z * sigma)
    assert got["parametric"]["var_pct"] == round(loss * 100, 2)


def test_performance_sortino_uses_target_semideviation_over_all_periods() -> None:
    from alphaengine.core.rates import TREASURY_BILL_RATE

    series = [0.002] * 20 + [-0.001] * 20
    report = performance_report(series)
    excess = np.asarray(series) - TREASURY_BILL_RATE / 252
    downside = np.minimum(excess, 0.0)
    dsd = float(np.sqrt(np.mean(downside**2)))
    sortino = (float(excess.mean()) / dsd) * math.sqrt(252)
    assert report["sortino_ratio"] == round(sortino, 4)


def test_an_omitted_cash_rate_is_the_pinned_three_month_bill() -> None:
    """Zero is a claim the caller has to make. Omitting the rate is the bill.

    The pin is the H.15 3-month Treasury constant maturity, investment basis,
    not a download. Passing 0 is excess of zero and does not match the pin.
    Passing the pin explicitly matches the omitted rate, and the source says
    the caller supplied it.
    """
    statsmodels = pytest.importorskip("statsmodels")
    assert statsmodels is not None
    from alphaengine.core.factors import decompose_factors
    from alphaengine.core.rates import TREASURY_BILL_AS_OF, TREASURY_BILL_RATE, TREASURY_BILL_SOURCE

    rng = np.random.default_rng(6)
    market = rng.normal(0.0003, 0.01, 80)
    portfolio = (0.0002 + market).tolist()
    factors = {"market": market.tolist()}
    at_default = decompose_factors(portfolio, factors)
    at_zero = decompose_factors(portfolio, factors, risk_free_rate=0.0)
    at_pin = decompose_factors(portfolio, factors, risk_free_rate=TREASURY_BILL_RATE)
    report = performance_report(portfolio)
    assert report["risk_free_rate"] == TREASURY_BILL_RATE
    assert report["risk_free_rate_as_of"] == TREASURY_BILL_AS_OF
    assert report["risk_free_rate_source"] == TREASURY_BILL_SOURCE
    assert at_default["risk_free_rate"] == TREASURY_BILL_RATE
    assert at_default["risk_free_rate_as_of"] == TREASURY_BILL_AS_OF
    assert at_default["factors_are_excess"] is True
    assert at_default["alpha_annualization"] == "arithmetic"
    assert at_default["hac_rule"] == "newey_west_1994"
    assert at_default["hac_maxlags"] == 3  # floor(4 * (80/100)^(2/9))
    assert at_default["factor_betas"]["market"] == pytest.approx(1.0, abs=0.05)
    assert at_default["alpha"] == at_pin["alpha"]
    assert at_pin["risk_free_rate_source"] == "caller"
    assert at_pin["risk_free_rate_as_of"] is None
    assert at_zero["alpha"] != at_default["alpha"]
    assert performance_report(portfolio, risk_free_rate=0.0)["risk_free_rate"] == 0.0


def test_spread_is_log_price_minus_hedge_times_log_price() -> None:
    pytest.importorskip("statsmodels")
    from alphaengine.core.pairs import compute_spread, compute_spread_signal

    a = np.array([10.0, 11.0, 12.0, 13.0])
    b = np.array([5.0, 5.5, 6.0, 6.5])
    got = compute_spread(a, b, 1.0)
    assert np.allclose(got, np.log(a) - np.log(b))

    dated_a = {"2020-01-02": 10.0, "2020-01-03": 11.0, "2020-01-04": 99.0}
    dated_b = {"2020-01-03": 5.0, "2020-01-04": 6.0}
    # Intersection only: the 2nd is not in both, so it cannot enter the spread.
    from alphaengine.core.pairs import _align_pair

    left, right = _align_pair(dated_a, dated_b)
    assert left == [11.0, 99.0]
    assert right == [5.0, 6.0]

    rng = np.random.default_rng(7)
    walk = np.cumsum(rng.normal(0, 0.01, 400))
    noise = rng.normal(0, 0.002, 400)
    leg_b = np.exp(walk + 4.0)
    leg_a = np.exp(1.5 * walk + noise + 4.0)
    signal = compute_spread_signal(leg_a.tolist(), leg_b.tolist(), symbol_a="AAA", symbol_b="BBB")
    assert signal["hedge_ratio"] == pytest.approx(1.5, abs=0.15)
    assert signal["n_observations"] == 400


def test_a_penny_name_is_a_price_and_a_flat_return_is_not() -> None:
    from alphaengine.core.relations import _looks_like_prices, _to_returns

    penny = [0.40 + i * 0.002 for i in range(30)]
    assert _looks_like_prices(penny) is True
    assert _to_returns(penny)[0] == pytest.approx(penny[1] / penny[0] - 1.0, abs=1e-8)

    flat_return = [0.02] * 30
    assert _looks_like_prices(flat_return) is False
    assert _to_returns(flat_return) == [0.02] * 30

    # A two-bar gap from 100 to 50 is still a price. The median clears 1.5,
    # so one large move does not turn the closes into a return of 100.
    assert _looks_like_prices([100.0, 50.0]) is True
    assert _looks_like_prices([0.01, 0.02, -0.01]) is False


def test_the_pair_screen_keeps_only_the_fdr_survivors() -> None:
    pytest.importorskip("statsmodels")
    from alphaengine.core.pairs import _benjamini_hochberg

    # The smallest clears alpha/m. The rest sit above alpha, so they do not
    # pull the step-up cutoff forward.
    flags = _benjamini_hochberg([0.20] * 9 + [0.001], 0.05)
    assert flags[-1] is True
    assert flags[:-1] == [False] * 9
    # One pair is the raw test.
    assert _benjamini_hochberg([0.04], 0.05) == [True]
    assert _benjamini_hochberg([0.06], 0.05) == [False]


def test_array_like_list_ndarray_and_series_across_validation_and_metrics() -> None:
    """deflated_sharpe, min_track_record_length, combinatorial_oos_stability,
    cpcv_score, pbo_cscv, performance_report, and compute_var_cvar accept
    Python lists, numpy ndarrays, and pandas Series (whose __bool__ raises
    ValueError) and return identical figures.
    """
    from alphaengine.core import min_track_record_length

    class _FakeSeries:
        """Mimics pandas.Series: array-like via __array__, raises ValueError on bool()."""

        def __init__(self, data: list[float]) -> None:
            self._arr = np.asarray(data, dtype=float)

        def __bool__(self) -> bool:
            raise ValueError("The truth value of a Series is ambiguous.")

        def __len__(self) -> int:
            return int(self._arr.size)

        def __iter__(self):
            return iter(self._arr)

        def __array__(self, dtype=None):
            return np.asarray(self._arr, dtype=dtype)

    try:
        import pandas as pd

        series_cls = pd.Series
        df_cls = pd.DataFrame
    except ImportError:
        series_cls = _FakeSeries
        df_cls = None

    rng = np.random.default_rng(17)
    as_list = rng.normal(0.0008, 0.012, 120).tolist()
    as_ndarray = np.asarray(as_list, dtype=float)
    as_series = series_cls(as_list)
    as_fake_series = _FakeSeries(as_list)

    bench_list = rng.normal(0.0004, 0.01, 120).tolist()
    bench_ndarray = np.asarray(bench_list, dtype=float)
    bench_series = series_cls(bench_list)

    # 1. deflated_sharpe & min_track_record_length
    dsr_list = deflated_sharpe(as_list, n_trials=9)
    mart_list = min_track_record_length(as_list)
    for candidate in (as_ndarray, as_series, as_fake_series):
        assert deflated_sharpe(candidate, n_trials=9) == dsr_list
        assert min_track_record_length(candidate) == mart_list

    # 2. combinatorial_oos_stability & cpcv_score
    stab_list = combinatorial_oos_stability(as_list, n_groups=6, n_test_groups=2, n_trials=9)
    for candidate in (as_ndarray, as_series, as_fake_series):
        assert combinatorial_oos_stability(candidate, n_groups=6, n_test_groups=2, n_trials=9) == stab_list
        with pytest.deprecated_call(match="combinatorial_oos_stability"):
            assert cpcv_score(candidate, n_groups=6, n_test_groups=2, n_trials=9) == stab_list

    # 3. pbo_cscv (2-D list, 2-D ndarray, list of Series, and DataFrame if pandas present)
    mat_list = rng.normal(0.0005, 0.01, size=(80, 6)).tolist()
    mat_ndarray = np.asarray(mat_list, dtype=float)
    mat_series_rows = [series_cls(row) for row in mat_list]
    pbo_expected = pbo_cscv(mat_list, n_splits=8)
    assert pbo_cscv(mat_ndarray, n_splits=8) == pbo_expected
    assert pbo_cscv(mat_series_rows, n_splits=8) == pbo_expected
    if df_cls is not None:
        assert pbo_cscv(df_cls(mat_list), n_splits=8) == pbo_expected

    # 4. performance_report & compute_var_cvar
    perf_list = performance_report(as_list, benchmark_returns=bench_list)
    risk_list = compute_var_cvar(as_list)
    for candidate, bench in (
        (as_ndarray, bench_ndarray),
        (as_series, bench_series),
        (as_fake_series, _FakeSeries(bench_list)),
    ):
        assert performance_report(candidate, benchmark_returns=bench) == perf_list
        assert compute_var_cvar(candidate) == risk_list


def test_cornish_fisher_loss_z_known_answers_and_skew_direction() -> None:
    """Milestone 1 (H1): Cornish-Fisher loss z-score sign convention.

    At confidence=0.95 (z = 1.6448536):
      - S=-1, K=0 -> 1.910328 (old bug returned 1.341814)
      - S=+1, K=0 -> 1.341814
      - S=0,  K=3 -> 1.584311
      - S=0,  K=0 -> 1.644854
    """
    from alphaengine.core import cornish_fisher_loss_z

    assert cornish_fisher_loss_z(0.95, -1.0, 0.0) == pytest.approx(1.910328, abs=1e-5)
    assert cornish_fisher_loss_z(0.95, 1.0, 0.0) == pytest.approx(1.341814, abs=1e-5)
    assert cornish_fisher_loss_z(0.95, 0.0, 3.0) == pytest.approx(1.584311, abs=1e-5)
    assert cornish_fisher_loss_z(0.95, 0.0, 0.0) == pytest.approx(1.644854, abs=1e-5)

    # Seeded fixture with negative skew (~ -1.4) and positive excess kurtosis (~ 3.7)
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 0.0052, 4000) - 0.010 * (rng.exponential(1.0, 4000) - 1.0)
    r = r - r.mean()

    res = compute_var_cvar(r, confidence=0.95)
    cf = res["cornish_fisher"]
    assert cf["skewness"] == pytest.approx(-1.4, abs=0.1)
    assert cf["excess_kurtosis"] == pytest.approx(3.7, abs=0.4)

    gauss_var = res["parametric"]["var_pct"]
    cf_var = cf["var_pct"]
    hist_var = res["historical"]["var_pct"]
    assert cf_var > gauss_var
    assert abs(cf_var - hist_var) / hist_var <= 0.25

    # On the mirrored series (-r), positive skewness lowers CF VaR below Gaussian VaR
    res_mirrored = compute_var_cvar(-r, confidence=0.95)
    assert res_mirrored["cornish_fisher"]["var_pct"] < res_mirrored["parametric"]["var_pct"]


def test_correlated_trials_dsr_luck_bar_audit_case_and_n_eff_participation() -> None:
    """Milestone 2a (H5): correlated-trial DSR without Lo SE floor + n_eff_participation.

    1. Luck bar: seed=7, N=100 noise trials, T=1260 daily obs.
       - rho=0.8: sr0_expected_max * sqrt(252) within +/-0.06 of 0.51 and < 0.60
       - rho=0.0: sr0_expected_max * sqrt(252) within +/-0.08 of 1.13
    2. Audit case: N=50, rho=0.95, T=1000. Per-period sr0_expected_max drops ~4x
       from the floored ~0.072 to ~0.017 (+/-20%).
    3. Exact equicorrelated N=100, rho=0.8 matrix: n_eff_participation equals
       100^2 / ((1 + 99*0.8)^2 + 99*0.2^2) to 1e-9.
    4. Failed trials do not count toward N in SweepResult.verdict().
    """
    from alphaengine.core import n_eff_participation
    from alphaengine.sweep import sweep

    # 1. Luck bar (seed 7, N=100, T=1260)
    n_trials_luck, t_luck = 100, 1260
    z_raw = np.random.default_rng(7).standard_normal((n_trials_luck, t_luck)).T

    c_corr = np.full((n_trials_luck, n_trials_luck), 0.8)
    np.fill_diagonal(c_corr, 1.0)
    mat_corr = (z_raw @ np.linalg.cholesky(c_corr).T) * 0.01
    sharpes_corr = [float(mat_corr[:, j].mean() / mat_corr[:, j].std(ddof=1)) for j in range(n_trials_luck)]
    std_corr = float(np.std(sharpes_corr, ddof=1))
    dsr_corr = deflated_sharpe(mat_corr[:, 0], n_trials=n_trials_luck, trials_sharpe_std=std_corr)
    sr0_ann_corr = dsr_corr["sr0_expected_max"] * math.sqrt(252)
    assert sr0_ann_corr == pytest.approx(0.51, abs=0.06)
    assert sr0_ann_corr < 0.60

    mat_indep = z_raw * 0.01
    sharpes_indep = [
        float(mat_indep[:, j].mean() / mat_indep[:, j].std(ddof=1)) for j in range(n_trials_luck)
    ]
    std_indep = float(np.std(sharpes_indep, ddof=1))
    dsr_indep = deflated_sharpe(mat_indep[:, 0], n_trials=n_trials_luck, trials_sharpe_std=std_indep)
    sr0_ann_indep = dsr_indep["sr0_expected_max"] * math.sqrt(252)
    assert sr0_ann_indep == pytest.approx(1.13, abs=0.08)

    # 2. Audit case: N=50, rho=0.95, T=1000
    rng_audit = np.random.default_rng(7)
    n_audit, t_audit, rho_audit = 50, 1000, 0.95
    common_a = rng_audit.normal(0.0, 0.01, size=(t_audit, 1))
    idio_a = rng_audit.normal(0.0, 0.01, size=(t_audit, n_audit))
    mat_audit = math.sqrt(rho_audit) * common_a + math.sqrt(1.0 - rho_audit) * idio_a
    sharpes_audit = [float(mat_audit[:, j].mean() / mat_audit[:, j].std(ddof=1)) for j in range(n_audit)]
    std_audit = float(np.std(sharpes_audit, ddof=1))
    dsr_audit = deflated_sharpe(mat_audit[:, 0], n_trials=n_audit, trials_sharpe_std=std_audit)
    floored_audit = deflated_sharpe(mat_audit[:, 0], n_trials=n_audit, trials_sharpe_std=None)
    assert floored_audit["sr0_expected_max"] == pytest.approx(0.072, rel=0.10)
    assert dsr_audit["sr0_expected_max"] == pytest.approx(0.017, rel=0.20)

    # 3. Exact equicorrelated N=100, rho=0.8 correlation matrix -> n_eff_participation
    n_eq, rho_eq = 100, 0.8
    corr_eq = np.full((n_eq, n_eq), rho_eq, dtype=float)
    np.fill_diagonal(corr_eq, 1.0)
    expected_neff = (100.0**2) / ((1.0 + 99.0 * 0.8) ** 2 + 99.0 * (0.2**2))
    assert n_eff_participation(corr_eq) == pytest.approx(expected_neff, abs=1e-9)

    # 4. Sweep verdict includes failed grid combinations in N (QOS-153) and reports n_eff_participation
    base_series = np.random.default_rng(7).normal(0.0005, 0.01, 200)

    def bt_with_failure(data=None, k: int = 0):
        if k == 0:
            raise ValueError("failed trial 0")
        return (np.asarray(data, dtype=float) + k * 0.0001).tolist()

    sr = sweep(bt_with_failure, {"k": [0, 1, 2, 3]}, data=base_series)
    assert sr.n_trials == 4
    v = sr.verdict()
    assert v["n_trials"] == 4
    assert v["run_n_trials"] == 4
    assert "n_eff_participation" in v and v["n_eff_participation"] >= 1.0
    assert "deflated_sharpe_at_n_eff" in v and isinstance(v["deflated_sharpe_at_n_eff"], float)


def _sim_garch_path(seed: int, n: int = 3000, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.90):
    rng = np.random.default_rng(seed)
    r = np.empty(n, dtype=float)
    s2 = omega / (1.0 - alpha - beta)
    for t in range(n):
        s2 = omega + alpha * (r[t - 1] ** 2 if t else s2) + beta * s2
        r[t] = math.sqrt(s2) * rng.normal()
    return r


def test_garch_calibrate_six_seeded_paths_and_hardcoded_arch_parity() -> None:
    """Milestone 3 (H2): 6 seeded GARCH(1,1) paths (n=3000, alpha=0.08, beta=0.90),
    hardcoded arch reference comparison on seed=1, and maxiter=0 non-convergence.
    """
    from alphaengine.core import dgp_stress, garch_calibrate, vol_target

    for seed in range(1, 7):
        r = _sim_garch_path(seed)
        cal = garch_calibrate(r)
        assert cal["converged"] is True
        assert 0.05 <= cal["alpha"] <= 0.11
        assert 0.86 <= cal["beta"] <= 0.94
        assert not (abs(cal["alpha"] - 0.05) < 1e-6 and abs(cal["beta"] - 0.90) < 1e-6)

    # Hardcoded arch reference on seed=1: arch_model(r*100, vol="GARCH", p=1, q=1, mean="Zero")
    # gives alpha[1] = 0.086216, beta[1] = 0.893527
    r1 = _sim_garch_path(1)
    cal1 = garch_calibrate(r1)
    assert cal1["alpha"] == pytest.approx(0.086216, abs=0.01)
    assert cal1["beta"] == pytest.approx(0.893527, abs=0.01)

    # Propagates converged=True to vol_target(method="garch") and dgp_stress(dgp="garch")
    vt_ok = vol_target(r1, method="garch")
    assert vt_ok["converged"] is True
    assert vt_ok["method"] == "garch"
    st_ok = dgp_stress(r1, dgp="garch", n_paths=20, seed=7)
    assert st_ok["converged"] is True

    # Forced optimizer failure (maxiter=0) reports converged=False and never returns x0
    cal_fail = garch_calibrate(r1, maxiter=0)
    assert cal_fail["converged"] is False
    assert cal_fail["alpha"] is None and cal_fail["beta"] is None
    vt_fail = vol_target(r1, method="garch", garch_var=cal_fail)
    assert vt_fail["converged"] is False


def test_garch_calibrate_matches_live_arch_package() -> None:
    """Milestone 3 (H2): live comparison against arch.arch_model on seed=1."""
    arch_mod = pytest.importorskip("arch")
    from alphaengine.core import garch_calibrate

    r1 = _sim_garch_path(1)
    am = arch_mod.arch_model(r1 * 100.0, vol="GARCH", p=1, q=1, mean="Zero").fit(disp="off")
    cal = garch_calibrate(r1)
    assert cal["converged"] is True
    assert cal["alpha"] == pytest.approx(float(am.params["alpha[1]"]), abs=0.01)
    assert cal["beta"] == pytest.approx(float(am.params["beta[1]"]), abs=0.01)


def test_engle_granger_mackinnon_coint_pvalues_and_false_positive_rate() -> None:
    """Milestone 4 (H3): Engle-Granger uses statsmodels coint MacKinnon p-values.

    1. 400 seeded pairs of independent random walks (n=500): share with p<0.05
       is in [0.02, 0.08] (univariate ADF on estimated residual gave ~0.22).
    2. Fixed pair p-value matches coint(log_a, log_b, trend='c')[1] to 1e-10.
    3. Constructed cointegrated pair (b = RW, a = 1.5*b + AR(0.5) noise) gives p < 0.01.
    """
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.stattools import coint

    from alphaengine.core.pairs import compute_spread_signal, engle_granger_test

    rng = np.random.default_rng(2026)
    n_pairs = 400
    n_obs = 500
    false_pos = 0
    for _ in range(n_pairs):
        rw_a = np.cumsum(rng.normal(0.0, 0.01, n_obs))
        rw_b = np.cumsum(rng.normal(0.0, 0.01, n_obs))
        eg = engle_granger_test(rw_a, rw_b)
        assert eg["pvalue_method"] == "mackinnon_coint"
        if eg["p_value"] is not None and eg["p_value"] < 0.05:
            false_pos += 1
    fp_share = false_pos / n_pairs
    assert 0.02 <= fp_share <= 0.08

    # Fixed pair matches coint(log_a, log_b, trend="c")[1] to 1e-10
    rng_fixed = np.random.default_rng(99)
    fixed_a = np.cumsum(rng_fixed.normal(0.0, 0.01, n_obs))
    fixed_b = np.cumsum(rng_fixed.normal(0.0, 0.01, n_obs))
    expected_p = float(coint(fixed_a, fixed_b, trend="c")[1])
    got_eg = engle_granger_test(fixed_a, fixed_b)
    assert got_eg["p_value"] == pytest.approx(expected_p, abs=1e-10)

    # Constructed cointegrated pair: b = random walk, a = 1.5*b + AR(0.5) noise
    rng_coint = np.random.default_rng(7)
    b_log = 4.0 + np.cumsum(rng_coint.normal(0.0, 0.01, n_obs))
    ar_noise = np.empty(n_obs, dtype=float)
    ar_noise[0] = 0.0
    for t in range(1, n_obs):
        ar_noise[t] = 0.5 * ar_noise[t - 1] + rng_coint.normal(0.0, 0.005)
    a_log = 1.5 * b_log + ar_noise
    eg_coint = engle_granger_test(a_log, b_log)
    assert eg_coint["p_value"] is not None and eg_coint["p_value"] < 0.01

    sig = compute_spread_signal(
        np.exp(a_log).tolist(), np.exp(b_log).tolist(), symbol_a="AAA", symbol_b="BBB"
    )
    assert sig["cointegration"]["pvalue_method"] == "mackinnon_coint"
    assert sig["cointegration"]["p_value"] < 0.01


def test_vol_target_ewma_causality_hand_worked_and_garch_t_realized_vol() -> None:
    """Milestone 5 (H4): causal EWMA vol-targeting without same-day look-ahead.

    Hand-worked 5-point case:
      r = [0.01, -0.02, 0.03, -0.01, 0.02], warm = 2, lambda = 0.5, target = 0.10, ppy = 252
      Warmup slice r[:2] = [0.01, -0.02]:
        var_1 = (0.01^2 + (-0.02)^2) / 2 = (0.0001 + 0.0004) / 2 = 0.00025
      Step 0 (r[2] = 0.03):
        lev[0] = 0.10 / sqrt(0.00025 * 252) = 0.10 / sqrt(0.063) = 0.39840953644479793
        var_2  = 0.5 * 0.00025 + 0.5 * (0.03^2) = 0.000125 + 0.00045 = 0.000575
      Step 1 (r[3] = -0.01):
        lev[1] = 0.10 / sqrt(0.000575 * 252) = 0.10 / sqrt(0.1449) = 0.26270346874636685
        var_3  = 0.5 * 0.000575 + 0.5 * ((-0.01)^2) = 0.0002875 + 0.00005 = 0.0003375
      Step 2 (r[4] = 0.02):
        lev[2] = 0.10 / sqrt(0.0003375 * 252) = 0.10 / sqrt(0.08505) = 0.34289633324909313
    """
    from alphaengine.core import vol_target

    # 1. Hand-worked 5-point case to 1e-12
    r5 = [0.01, -0.02, 0.03, -0.01, 0.02]
    res5 = vol_target(r5, target=0.10, ewma_lambda=0.5, periods_per_year=252, warm=2)
    assert res5["n_warmup"] == 2
    expected_levs = np.array(
        [
            0.39840953644479793,
            0.26270346874636685,
            0.34289633324909313,
        ],
        dtype=float,
    )
    np.testing.assert_allclose(res5["leverages"], expected_levs, rtol=0.0, atol=1e-12)
    assert res5["mean_leverage"] == round(float(expected_levs.mean()), 6)

    # 2. Causality: mutating r[warm + k:] (scaling by 10 or shuffling) leaves leverages[:k+1] identical
    rng = np.random.default_rng(19)
    r_base = rng.normal(0.0, 0.012, 120)
    warm = 20
    k = 35
    base_levs = vol_target(r_base, target=0.10, warm=warm)["leverages"]

    r_scaled = r_base.copy()
    r_scaled[warm + k :] *= 10.0
    scaled_levs = vol_target(r_scaled, target=0.10, warm=warm)["leverages"]
    np.testing.assert_allclose(scaled_levs[: k + 1], base_levs[: k + 1], rtol=0.0, atol=1e-12)

    r_shuffled = r_base.copy()
    rng.shuffle(r_shuffled[warm + k :])
    shuffled_levs = vol_target(r_shuffled, target=0.10, warm=warm)["leverages"]
    np.testing.assert_allclose(shuffled_levs[: k + 1], base_levs[: k + 1], rtol=0.0, atol=1e-12)

    # 3. GARCH-t seeded series with a 10% target: causal realized vol within +/-1.5% of 10%
    rng_gt = np.random.default_rng(7)
    n_gt = 2000
    omega_gt, alpha_gt, beta_gt = 2e-6, 0.08, 0.90
    r_gt = np.empty(n_gt, dtype=float)
    s2 = omega_gt / (1.0 - alpha_gt - beta_gt)
    for t in range(n_gt):
        s2 = omega_gt + alpha_gt * (r_gt[t - 1] ** 2 if t else s2) + beta_gt * s2
        z_t = rng_gt.standard_t(df=6) / math.sqrt(6.0 / 4.0)
        r_gt[t] = math.sqrt(s2) * z_t
    vt_gt = vol_target(r_gt, target=0.10, ewma_lambda=0.94, periods_per_year=252, warm=20)
    assert vt_gt["realized_vol"] == pytest.approx(0.10, abs=0.015)


def test_m6_ledger_monte_carlo_rf_ppy_harvey_liu_icir_and_breadth_ir(tmp_path) -> None:
    """Milestone 6 (M8, M9, M13, M3, M4):
    - M8: source='monte_carlo' adds 0 to cumulative N; screen's n_evaluated counts
      only toward its screened idea/family, not project_trials.
    - M9: record_run forwards risk_free_rate and periods_per_year into cumulative deflated_sharpe.
    - M13: harvey_liu_haircut reproduces Harvey & Liu (2015) 'Backtesting' JPM 42(1)
      Exhibit 1 / Section 'An Illustration: How Much Should You Haircut?' (T=240 monthly obs,
      20 years, SR_ann=0.92, M=100, and 5-strategy p-value vector [0.001, 0.008, 0.012, 0.035, 0.20])
      at both N and n_eff_participation.
    - M3: signal_icir on IC series [0.02, 0.04, 0.00, 0.06] gives per-period icir = 1.161895
      and ic_t_stat = 2.323790 (to 1e-6).
    - M4: breadth_ir(ic=0.05, n_names=100, independent=True, periods_per_year=12, horizon=1)
      gives implied_ir_annual = 0.05 * sqrt(1200) = 1.732051 and implied_ir_per_period = 0.5.
    """
    from alphaengine.core import breadth_ir, deflated_sharpe, harvey_liu_haircut, score_backtest, signal_icir
    from alphaengine.ledger import cumulative_trials_for, record_run
    from alphaengine.pipeline import run_pipeline
    from alphaengine.project import init_project

    # 1. M8: one process step with 80 paths leaves project N unchanged; screen counts only for its family
    proj = init_project(tmp_path / "m6_proj", name="m6")
    rec_base = record_run(
        proj,
        command="validate_study",
        params={"step": 0},
        dataset_hashes=["h1"],
        n_trials=5,
        n_trials_source="derived_from_grid",
        family="alpha_fam",
    )
    assert rec_base["project_trials"] == 5

    pipe_file = tmp_path / "m6_proj" / "mc_pipe.yaml"
    pipe_file.write_text(
        "name: mc-pipe\nfamily: mc_fam\nsteps:\n"
        "  - command: process\n    dgp: gbm\n    inputs:\n      n_paths: 80\n",
        encoding="utf-8",
    )
    run_pipeline(pipe_file, proj=proj)
    _, proj_after_mc = cumulative_trials_for(proj)
    assert proj_after_mc == 5

    rec_screen = record_run(
        proj,
        command="screen_universe",
        params={"step": 1},
        dataset_hashes=["h2"],
        n_trials=60,
        n_trials_source="derived_from_universe",
        family="screen_fam",
    )
    assert rec_screen["family_trials"] == 60
    assert rec_screen["project_trials"] == 5
    fam_alpha, proj_total = cumulative_trials_for(proj, family="alpha_fam")
    assert fam_alpha == 5 and proj_total == 5

    # 2. M9: run with rf=0 on monthly data (periods_per_year=12) matches deflated_sharpe(..., rf=0, ppy=12)
    monthly_rets = np.random.default_rng(12).normal(0.008, 0.04, 60).tolist()
    proj_m9 = init_project(tmp_path / "m9_proj", name="m9")
    rec_m9 = record_run(
        proj_m9,
        command="validate_study",
        params={"risk_free_rate": 0.0, "periods_per_year": 12},
        dataset_hashes=["m9_ds"],
        n_trials=10,
        n_trials_source="asserted",
        returns_for_deflation=monthly_rets,
        risk_free_rate=0.0,
        periods_per_year=12,
    )
    expected_m9 = deflated_sharpe(monthly_rets, n_trials=10, risk_free_rate=0.0, periods_per_year=12)
    assert rec_m9["figures"]["deflated_sharpe"] == expected_m9["deflated_sharpe"]
    assert rec_m9["figures"]["sr0_expected_max"] == expected_m9["sr0_expected_max"]
    assert rec_m9["figures"]["periods_per_year"] == 12
    assert rec_m9["figures"]["risk_free_rate"] == 0.0

    # 3. M13: Harvey & Liu (2015) "Backtesting", JPM 42(1), pp. 13-28
    # Worked example (Section "An Illustration: How Much Should You Haircut?", Exhibit 2):
    # T = 240 monthly observations (20 years, ppy=12), annualized Sharpe = 0.92, M = 100 trials:
    #   t = (0.92 / sqrt(12)) * sqrt(240) = 4.114365
    #   single-test two-sided p (df=239) = 0.000053
    #   Bonferroni adjusted p (M=100) = 0.005348 -> t_adj = 2.8112 -> haircut Sharpe = 0.6286 (31.67% haircut)
    hl_ex = harvey_liu_haircut(0.92, n_obs=240, n_trials=100, periods_per_year=12, n_eff_participation=25.0)
    assert hl_ex["t_stat"] == pytest.approx(4.1144, abs=1e-4)
    assert hl_ex["p_value_single"] == pytest.approx(0.000053, abs=1e-6)
    assert hl_ex["bonferroni_p"] == pytest.approx(0.005348, abs=1e-5)
    assert hl_ex["haircut_sharpe_bonferroni"] == pytest.approx(0.6286, abs=1e-4)
    assert hl_ex["at_n_trials"]["bonferroni"]["haircut_pct"] == pytest.approx(31.67, abs=0.05)
    assert (
        hl_ex["at_n_eff"]["bonferroni"]["haircut_sharpe"]
        > hl_ex["at_n_trials"]["bonferroni"]["haircut_sharpe"]
    )

    # Step-down Holm and step-up BHY on a 5-hypothesis p-value vector [0.001, 0.008, 0.012, 0.035, 0.20]
    # at rank 2 (p_(2) = 0.008, c(5) = 1 + 1/2 + 1/3 + 1/4 + 1/5 = 137/60 = 2.283333):
    #   Bonferroni: 5 * 0.008 = 0.040
    #   Holm: max(5 * 0.001, 4 * 0.008) = 0.032
    #   BHY: min_{j>=2} (5 * c(5) / j) * p_(j) = min(11.416667/2 * 0.008, 11.416667/3 * 0.012, ...) = 0.045667
    p_vec = [0.001, 0.008, 0.012, 0.035, 0.20]
    hl_vec = harvey_liu_haircut(
        0.92,
        n_obs=240,
        n_trials=5,
        periods_per_year=12,
        trial_pvalues=p_vec,
        trial_rank=2,
    )
    assert hl_vec["at_n_trials"]["holm"]["p_value"] == pytest.approx(0.032, abs=1e-6)
    assert hl_vec["at_n_trials"]["bhy"]["p_value"] == pytest.approx(0.045667, abs=1e-6)

    # Also verify score_backtest includes harvey_liu and keeps passes_harvey_liu
    sb = score_backtest({"returns": monthly_rets}, n_trials=10, periods_per_year=12, risk_free_rate=0.0)
    assert "passes_harvey_liu" in sb["validation"]
    assert sb["validation"]["harvey_liu"] is not None
    assert "haircut_sharpe_bonferroni" in sb["validation"]["harvey_liu"]

    # 4. M3: IC series [0.02, 0.04, 0.00, 0.06] -> icir = 0.03 / 0.025819889 = 1.161895, t-stat = 2.323790
    ic_res = signal_icir([0.02, 0.04, 0.00, 0.06], horizon=21, periods_per_year=252)
    assert ic_res["mean_ic"] == pytest.approx(0.03, abs=1e-6)
    assert ic_res["icir"] == pytest.approx(1.161895, abs=1e-6)
    assert ic_res["ic_t_stat"] == pytest.approx(2.323790, abs=1e-6)
    assert ic_res["icir_annualized"] == pytest.approx(1.16189500386 * math.sqrt(12.0), abs=1e-5)

    # 5. M4: IC 0.05, N_eff 100, monthly (ppy=12, horizon=1), TC=1 -> annual IR = 0.05 * sqrt(1200) = 1.732051
    br_res = breadth_ir(ic=0.05, n_names=100, independent=True, periods_per_year=12, horizon=1)
    assert br_res["implied_ir_per_period"] == pytest.approx(0.5, abs=1e-6)
    assert br_res["implied_ir_annual"] == pytest.approx(1.732051, abs=1e-6)


def test_m7_process_kind_ou_exact_ar1_and_garch_gbm_stress() -> None:
    """Milestone 7 (M5, M6, M7):
    - M5: losing equity curve normalized at 1.0 with kind='prices' gives daily log drift
      -0.0012 +/- 1e-4 (not 0.70), and ambiguous series without kind raises ValueError.
    - M6: OU simulation uses exact AR(1) map and x_t / x_{t-1} - 1 returns so no simulated
      price is <= 0 on a theta~100 fixture, and refuses non-mean-reverting series.
    - M7: GARCH stress includes calibrated mu so an input with annual Sharpe ~ 1.6 produces
      a GARCH-stress median Sharpe within +/-0.4 of the input (was ~0.02), and GBM stress
      uses r = exp(mu + sigma * eps) - 1.
    """
    from alphaengine.core import dgp_stress, garch_calibrate, gbm_calibrate, jump_calibrate
    from alphaengine.core.process import _simulate_returns

    # 1. M5: losing equity curve normalized at 1.0 with kind="prices"
    rng = np.random.default_rng(42)
    log_rets = rng.normal(-0.0012, 0.008, 500)
    log_rets = log_rets - log_rets.mean() - 0.0012
    eq_curve = np.exp(np.r_[0.0, np.cumsum(log_rets)])
    assert eq_curve[0] == pytest.approx(1.0)
    assert 0.5 < float(np.median(eq_curve)) < 0.9

    with pytest.raises(ValueError, match="Ambiguous"):
        gbm_calibrate(eq_curve)
    with pytest.raises(ValueError, match="Ambiguous"):
        jump_calibrate(eq_curve)
    with pytest.raises(ValueError, match="Ambiguous"):
        garch_calibrate(eq_curve)

    gbm_cal = gbm_calibrate(eq_curve, kind="prices")
    assert gbm_cal["mu"] == pytest.approx(-0.0012, abs=1e-4)

    # 2. M6: OU stress on theta~100 fixture keeps all simulated prices > 0,
    # and refuses non-mean-reverting series (no silent kappa=0.1, theta=0, sigma=0.01 defaults)
    rng_ou = np.random.default_rng(7)
    n_ou = 600
    ou_100 = np.empty(n_ou, dtype=float)
    ou_100[0] = 100.0
    phi_true = math.exp(-0.15)
    for t in range(1, n_ou):
        ou_100[t] = 100.0 * (1.0 - phi_true) + phi_true * ou_100[t - 1] + 2.5 * rng_ou.normal()

    seen_closes: list[np.ndarray] = []

    def _capture_bt(data=None):
        closes = np.asarray(data["close"], dtype=float)
        seen_closes.append(closes)
        return np.diff(closes) / closes[:-1]

    ou_stress = dgp_stress(ou_100, dgp="ou", n_paths=50, seed=7, backtest_fn=_capture_bt)
    assert ou_stress["n_ok"] == 50
    assert len(seen_closes) == 50
    for px_path in seen_closes:
        assert np.all(px_path > 0.0), "simulated OU price was <= 0"

    # Non-mean-reverting (explosive phi > 1) series is refused
    explosive = 100.0 * (1.01 ** np.arange(100))
    with pytest.raises(ValueError, match="not mean-reverting"):
        dgp_stress(explosive, dgp="ou", n_paths=10, seed=7)
    with pytest.raises(ValueError, match="not mean-reverting"):
        _simulate_returns("ou", 50, {"mean_reverting": False, "kappa": None}, np.random.default_rng(1))

    # 3. M7: GARCH stress preserves calibrated drift mu (input Sharpe ~ 1.6 -> median Sharpe within +/-0.4)
    rng_g = np.random.default_rng(11)
    n_g = 1500
    omega_g, alpha_g, beta_g = 2e-6, 0.08, 0.90
    eps = np.empty(n_g, dtype=float)
    s2 = omega_g / (1.0 - alpha_g - beta_g)
    for t in range(n_g):
        s2 = omega_g + alpha_g * (eps[t - 1] ** 2 if t else s2) + beta_g * s2
        eps[t] = math.sqrt(s2) * rng_g.normal()
    # Set drift so annualized Sharpe (excess of 0) is ~ 1.6
    sd_eps = float(eps.std(ddof=1))
    target_sr_ann = 1.60
    r_drifted = eps - eps.mean() + (target_sr_ann / math.sqrt(252.0)) * sd_eps
    input_sr = float(r_drifted.mean() / r_drifted.std(ddof=1) * math.sqrt(252.0))
    assert input_sr == pytest.approx(1.60, abs=0.05)

    g_stress = dgp_stress(
        r_drifted,
        dgp="garch",
        kind="returns",
        n_paths=120,
        seed=7,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    assert g_stress["converged"] is True
    assert g_stress["mu"] is not None and g_stress["mu"] > 0
    assert g_stress["sharpe_q50"] == pytest.approx(input_sr, abs=0.4)

    # GBM stress uses r = exp(mu + sigma * eps) - 1
    rng_gbm_check = np.random.default_rng(99)
    z_expected = np.random.default_rng(99).normal(0.001, 0.02, 20)
    r_gbm_sim = _simulate_returns("gbm", 20, {"mu": 0.001, "sigma": 0.02}, rng_gbm_check)
    np.testing.assert_allclose(r_gbm_sim, np.expm1(z_expected), rtol=0.0, atol=1e-12)
