"""Compare the AI portfolio manager's optimized expected return with SPY."""

import json
import math

from .return_risk import PORTFOLIO_BENCHMARK, _finite_number


def _weighted_return(payload, forecasts, optimization):
    estimates = {row["ticker"]: row for row in forecasts["estimates"]}
    weighted_returns = []
    weights = []
    seen = set()
    for row in optimization["weights"]:
        ticker = row["ticker"]
        asset_class = row["asset_class"]
        weight = _finite_number(row["weight"], f"{ticker} weight")
        if ticker in seen or asset_class not in {"Equity", "Bond", "Cash"}:
            raise ValueError("Use distinct tickers and Equity, Bond or Cash positions.")
        if asset_class == "Cash" and weight < 0:
            raise ValueError("Universal requires nonnegative cash.")
        if weight < 0 and not payload["constraints"]["allow_short"]:
            raise ValueError("Short weights require the client's short-selling permission.")
        seen.add(ticker)
        weights.append(weight)
        if weight == 0:
            continue
        if asset_class == "Cash":
            cash_return = row.get("forecast_return")
            expected_return = payload["market"]["risk_free_rate"] if cash_return is None else cash_return
        else:
            estimate = estimates[ticker]
            if estimate["asset_class"] != asset_class:
                raise ValueError(f"{ticker} asset class differs from its return estimate.")
            expected_return = estimate["forecast_return"]
        weighted_returns.append(weight * _finite_number(expected_return, f"{ticker} annual return"))
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=0.001):
        raise ValueError("Signed portfolio weights must sum to 1, including cash.")
    return math.fsum(weighted_returns)


def run(payload: dict) -> dict:
    """Compare annual expected returns in the client's base currency."""
    results = payload.get("results", {})
    forecasts = results.get("return_risk", {})
    optimization = results.get("optimization", {})
    if any(result.get("status") != "ok" for result in (forecasts, optimization)):
        return {
            "status": "not_connected",
            "message": "Run return estimates and portfolio optimization before comparing.",
        }

    try:
        currency = payload["client"]["base_currency"]
        return_basis = "annual_nominal_base_currency"
        if forecasts["currency"] != currency or optimization.get("currency", currency) != currency:
            raise ValueError("Both returns must use the client's base currency.")
        for result in (forecasts, optimization):
            if result.get("return_basis", return_basis) != return_basis:
                raise ValueError("Both returns must use the annual nominal return basis.")
        if forecasts.get("benchmark_ticker") != PORTFOLIO_BENCHMARK:
            raise ValueError("The benchmark forecast must be for SPY.")

        spy_return = _finite_number(forecasts["benchmark_expected_return"], "SPY forecast")
        reported_return = optimization.get("expected_return")
        portfolio_return = (
            _weighted_return(payload, forecasts, optimization) if reported_return is None
            else _finite_number(reported_return, "Optimized portfolio expected return")
        )
        gap = portfolio_return - spy_return
        result = {
            "status": "ok",
            "currency": currency,
            "return_basis": return_basis,
            "benchmark_ticker": PORTFOLIO_BENCHMARK,
            "comparison": [
                {
                    "portfolio": "Optimized portfolio",
                    "expected_return": portfolio_return,
                    "expected_return_above_spy": gap,
                },
                {
                    "portfolio": "S&P 500 total return (SPY)",
                    "expected_return": spy_return,
                    "expected_return_above_spy": 0.0,
                },
            ],
        }
        json.dumps(result, allow_nan=False)
        return result
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
        return {"status": "error", "message": f"Benchmark comparison unavailable: {error}"}
