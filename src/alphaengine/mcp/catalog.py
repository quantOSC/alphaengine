"""Offline, closed-world interface shared by local MCP and hosted adapters."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .registry import call_mcp_tool, get_mcp_tool

# Explicit, reviewed names. A new workspace action can never appear automatically.
_FIELDS = {
    "backtest": ("signals prices", "slippage_bps commission_bps borrow_bps fill_timing"),
    "score_backtest": ("bt", "n_trials pnl_matrix risk_free_rate"),
    "deflated_sharpe": ("returns n_trials", "trials_sharpe_std risk_free_rate matrix n_eff"),
    "pbo_cscv": ("pnl_matrix", "n_splits max_combos"),
    "combinatorial_oos_stability": ("returns", "n_groups n_test_groups purge embargo n_trials"),
    "min_track_record_length": ("returns", "sr_benchmark confidence risk_free_rate"),
    "harvey_liu": ("sharpe_annualized n_obs n_trials", "n_obs_effective n_eff_participation"),
    "performance_report": ("returns", "equity_curve risk_free_rate periods_per_year"),
    "var_cvar": ("returns", "confidence horizon_days portfolio_value"),
    "screen_universe": ("prices", "universe rank_by top_n filters"),
    "fama_macbeth": ("signal prices", "horizon"),
    "quantile_book": ("signal prices", "horizon quantiles"),
    "hrp": ("cov_matrix", "names"),
    "risk_parity": ("cov_matrix", "names"),
    "vol_target": ("returns", "target_vol method ewma_lambda max_leverage"),
    "denoise_cov": ("cov_matrix", "n_obs"),
    "detone_cov": ("cov_matrix", ""),
    "ewma_cov": ("returns_matrix", "lambda_param"),
    "dgp_stress": ("returns", "dgp n_paths seed"),
    "ou_process": ("prices_or_spread", "dt"),
    "gbm_process": ("prices", "kind"),
    "jump_process": ("returns", "z kind"),
}


def _schema(op: str, field: str) -> dict[str, Any]:
    series = {"type": "array", "items": {"type": "number"}, "minItems": 1}
    if field in {"universe", "names"}:
        return {"type": "array", "items": {"type": "string"}}
    if field in {"cov_matrix", "matrix", "returns_matrix", "pnl_matrix"}:
        return {"type": "array", "items": series, "minItems": 1}
    if field == "prices" and op != "gbm_process" or field in {"signals", "signal", "bt", "filters"}:
        return {"type": "object"}
    if field in {"returns", "prices_or_spread", "prices", "equity_curve"}:
        return {
            **series,
            "description": "Decimal simple returns per period."
            if field == "returns"
            else "Time ordered observations.",
        }
    if field in {"kind", "rank_by", "fill_timing", "method", "dgp"}:
        return {"type": "string"}
    if field in {
        "n_obs",
        "n_trials",
        "n_splits",
        "max_combos",
        "n_groups",
        "n_test_groups",
        "purge",
        "embargo",
        "top_n",
        "horizon",
        "horizon_days",
        "periods_per_year",
        "quantiles",
        "n_paths",
        "seed",
    }:
        return {"type": "integer"}
    return {"type": "number"}


def catalog() -> list[dict[str, Any]]:
    tools = []
    for name, (required, optional) in _FIELDS.items():
        spec = get_mcp_tool(name)
        if spec.kind != "deterministic":
            raise ValueError("Stateful operation in offline catalog")
        fields = (required + " " + optional).split()
        schema = {
            "type": "object",
            "properties": {k: _schema(name, k) for k in fields},
            "required": required.split(),
            "additionalProperties": False,
        }
        tools.append(
            {
                **spec.to_dict(),
                "inputSchema": schema,
                "operation": f"alphaengine.{name}",
                "transport": "stdio",
                "usage": "local",
                "read_only": True,
            }
        )
    return tools


def digest(data: Any) -> str:
    raw = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def compute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Attach a deterministic receipt. A digest identifies content, not authorship."""
    if name not in _FIELDS or get_mcp_tool(name).kind != "deterministic":
        raise ValueError("Unknown offline operation")
    required, optional = _FIELDS[name]
    if not set(required.split()) <= arguments.keys() <= set((required + " " + optional).split()):
        raise ValueError("Check required and optional tool inputs")
    inputs = digest(arguments)
    result = call_mcp_tool(name, **arguments)
    record = {
        "schema": "alphaengine.computation.v1",
        "operation": f"alphaengine.{name}",
        "engine_version": result["engine_version"],
        "input_sha256": inputs,
        "result_sha256": digest(result),
    }
    return {"result": result, "record": {**record, "id": digest(record)}}


def verify(envelope: dict[str, Any], arguments: dict[str, Any]) -> bool:
    """Re-run against the caller's data. Never execute code or a workspace action from a record."""
    try:
        name = envelope["record"]["operation"].removeprefix("alphaengine.")
        return digest(envelope) == digest(compute(name, arguments))
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
        return False
