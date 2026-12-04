"""Annual equity return forecasts and CAPM estimates for Universal."""

import json
import math
import re
from statistics import covariance, fmean, variance

LOOKBACK_MONTHS = 60
MONTH_RE = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
BENCHMARK = "SPY"


def _month_number(month):
    if not isinstance(month, str) or not MONTH_RE.fullmatch(month):
        raise ValueError("Use YYYY-MM for each completed month.")
    year, number = map(int, month.split("-"))
    return year * 12 + number


def _number(value, label, minimum):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"{label} must be a finite decimal >= {minimum}.")
    return float(value)


def _estimate(payload, market_data):
    market = payload["market"]
    base_currency = payload["client"]["base_currency"]
    risk_free_rate = _number(market["risk_free_rate"], "Annual risk-free rate", -1)
    tickers = list(dict.fromkeys(market["reviewed_tickers"]))
    if not tickers:
        raise ValueError("Apply at least one reviewed equity ticker.")

    asset_classes = market_data["asset_classes"]
    unsupported = [ticker for ticker in tickers if asset_classes.get(ticker) != "Equity"]
    if unsupported:
        raise ValueError(f"Equity forecasts require Equity classification: {', '.join(unsupported)}.")

    history = market_data["return_history"]
    if history["frequency"] != "monthly" or history["currency"] != base_currency:
        raise ValueError("Supply monthly total returns in the client's base currency.")

    rows = sorted(history["observations"], key=lambda row: _month_number(row["month"]))
    months = [_month_number(row["month"]) for row in rows]
    if len(set(months)) != len(months):
        raise ValueError("Return history must contain one observation per month.")
    window = months[-LOOKBACK_MONTHS:]
    if len(window) != LOOKBACK_MONTHS or window[-1] - window[0] != LOOKBACK_MONTHS - 1:
        raise ValueError(f"Supply {LOOKBACK_MONTHS} consecutive completed months.")

    required = list(dict.fromkeys([*tickers, BENCHMARK]))
    returns = {ticker: [] for ticker in required}
    for row in rows[-LOOKBACK_MONTHS:]:
        for ticker in required:
            returns[ticker].append(
                _number(row["returns"].get(ticker), f"{ticker} return for {row['month']}", -1)
            )

    benchmark_returns = returns[BENCHMARK]
    benchmark_variance = variance(benchmark_returns)
    if benchmark_variance <= 0:
        raise ValueError("SPY returns must vary to estimate CAPM beta.")

    forecast = {ticker: 12 * fmean(returns[ticker]) for ticker in required}
    spy_forecast = forecast[BENCHMARK]
    estimates = []
    for ticker in tickers:
        beta = covariance(returns[ticker], benchmark_returns) / benchmark_variance
        capm_return = risk_free_rate + beta * (spy_forecast - risk_free_rate)
        estimates.append({
            "ticker": ticker,
            "asset_class": "Equity",
            "forecast_return": forecast[ticker],
            "capm_return": capm_return,
            "beta": beta,
            "expected_alpha": forecast[ticker] - capm_return,
        })

    return {
        "status": "ok",
        "return_basis": "annual_nominal_base_currency",
        "forecast_method": "60-month rolling mean, annualized arithmetically",
        "currency": base_currency,
        "as_of_month": rows[-1]["month"],
        "benchmark_ticker": BENCHMARK,
        "benchmark_expected_return": spy_forecast,
        "estimates": estimates,
        "annual_covariance": {
            "tickers": tickers,
            "values": [
                [12 * covariance(returns[left], returns[right]) for right in tickers]
                for left in tickers
            ],
        },
    }


def run(payload: dict) -> dict:
    """Run against the Universal workspace snapshot and prior market_data result."""
    market_data = payload.get("results", {}).get("market_data", {})
    if market_data.get("status") != "ok":
        return {"status": "not_connected", "message": "Run market_data successfully first."}
    try:
        result = _estimate(payload, market_data)
        json.dumps(result, allow_nan=False)
        return result
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
        return {"status": "error", "message": f"Return forecasts unavailable: {error}"}
