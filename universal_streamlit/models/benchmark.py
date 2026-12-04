"""Compare Universal's optimized portfolio with SPY and a 60/40 SPY–AGG mix."""

import json
import math

import pandas as pd

from .return_risk import (
    PORTFOLIO_BENCHMARK,
    TRADING_DAYS,
    _aligned_prices,
    _bond_ytm,
    _daily_returns,
    _dated_frame,
    _finite_number,
)

BOND_BENCHMARK = "AGG"
STOCK_SHARE = 0.60


def run(payload: dict) -> dict:
    """Report expected returns and annualized volatility on a common price sample."""
    results = payload.get("results", {})
    market_data = results.get("market_data", {})
    forecasts = results.get("return_risk", {})
    optimization = results.get("optimization", {})
    if any(result.get("status") != "ok" for result in (market_data, forecasts, optimization)):
        return {
            "status": "not_connected",
            "message": "Run market data, return estimates and portfolio optimization before comparing.",
        }

    try:
        currency = payload["client"]["base_currency"]
        if market_data["currency"] != currency or forecasts["currency"] != currency:
            raise ValueError("Prices and forecasts must use the client's base currency.")

        estimates = {row["ticker"]: row for row in forecasts["estimates"]}
        risky_weights = {}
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
                expected_return = (
                    row["forecast_return"] if row.get("forecast_return") is not None
                    else payload["market"]["risk_free_rate"]
                )
            else:
                estimate = estimates[ticker]
                if estimate["asset_class"] != asset_class:
                    raise ValueError(f"{ticker} asset class differs from its return estimate.")
                expected_return = estimate["forecast_return"]
                risky_weights[ticker] = weight
            weighted_returns.append(weight * _finite_number(expected_return, f"{ticker} annual return"))
        if not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=0.001):
            raise ValueError("Signed portfolio weights must sum to 1, including cash.")

        spy_return = _finite_number(forecasts["benchmark_expected_return"], "SPY forecast")
        agg_return = _bond_ytm(market_data, BOND_BENCHMARK)
        prices = _dated_frame(market_data["adjusted_close"]).astype(float)
        prices = _aligned_prices(
            prices.loc[:forecasts["as_of_date"]],
            [*risky_weights, PORTFOLIO_BENCHMARK, BOND_BENCHMARK],
        )
        daily = _daily_returns(prices)
        spy, agg = daily[PORTFOLIO_BENCHMARK], daily[BOND_BENCHMARK]
        mixed = STOCK_SHARE * spy + (1 - STOCK_SHARE) * agg
        portfolio = daily.mul(pd.Series(risky_weights, dtype=float)).sum(axis=1)
        rows = [
            ("Optimized portfolio", math.fsum(weighted_returns), portfolio),
            ("S&P 500 total return (SPY)", spy_return, spy),
            ("60% SPY / 40% AGG", STOCK_SHARE * spy_return + (1 - STOCK_SHARE) * agg_return, mixed),
        ]
        result = {
            "status": "ok",
            "currency": currency,
            "return_basis": "annual_nominal_base_currency",
            "risk_sample_start": daily.index[0].date().isoformat(),
            "risk_sample_end": daily.index[-1].date().isoformat(),
            "daily_observations": len(daily),
            "comparison": [
                {
                    "portfolio": name,
                    "expected_return": expected_return,
                    "annualized_volatility": float(returns.std() * math.sqrt(TRADING_DAYS)),
                    "expected_return_above_spy": expected_return - spy_return,
                }
                for name, expected_return, returns in rows
            ],
        }
        json.dumps(result, allow_nan=False)
        return result
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
        return {"status": "error", "message": f"Benchmark comparison unavailable: {error}"}
