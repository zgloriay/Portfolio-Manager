# Universal portfolio return forecasts

`universal_streamlit/models/return_risk.py` is an equity forecasting adapter for the Universal Streamlit app. It reads the workspace supplied to `run(payload)` and returns JSON-compatible equity forecasts, SPY's expected return, CAPM estimates, and an annualized sample covariance matrix. It uses Python's standard library (Python 3.10 or later).

## Market data input

The adapter reads `payload["client"]["base_currency"]`, `payload["market"]["reviewed_tickers"]`, and `payload["market"]["risk_free_rate"]` (annual decimal). The market-data adapter supplies the following result at `payload["results"]["market_data"]`:

```json
{
  "status": "ok",
  "asset_classes": {"AAPL": "Equity", "MSFT": "Equity"},
  "return_history": {
    "frequency": "monthly",
    "currency": "CAD",
    "observations": [
      {"month": "2026-10", "returns": {"SPY": 0.015, "AAPL": 0.023, "MSFT": -0.008}},
      {"month": "2026-11", "returns": {"SPY": -0.004, "AAPL": 0.012, "MSFT": 0.031}}
    ]
  }
}
```

The sample shows two rows. Supply at least 60 consecutive completed months, one row per calendar month, with SPY and every reviewed ticker present in each of the latest 60 rows. Express total returns as decimals, including dividends and splits through a total-return series, and convert to the client's base currency before passing them in. For an unhedged foreign asset, compound the local total return with the change in base-currency units per unit of foreign currency: `(1 + local_return) * (1 + fx_return) - 1`.

The adapter currently accepts equity selections. A mixed equity-bond portfolio requires a separate bond forecast model and a combined handoff to the optimizer.

## Forecast output

Illustrative output for a successful single-equity run:

```json
{
  "status": "ok",
  "return_basis": "annual_nominal_base_currency",
  "forecast_method": "60-month rolling mean, annualized arithmetically",
  "currency": "CAD",
  "as_of_month": "2026-11",
  "benchmark_ticker": "SPY",
  "benchmark_expected_return": 0.08,
  "estimates": [
    {
      "ticker": "AAPL",
      "asset_class": "Equity",
      "forecast_return": 0.10,
      "capm_return": 0.09,
      "beta": 1.20,
      "expected_alpha": 0.01
    }
  ],
  "annual_covariance": {"tickers": ["AAPL"], "values": [[0.04]]}
}
```

Forecasts use 12 times the mean monthly total return over the last 60 months. Beta is the slope of the monthly equity returns on SPY returns with an intercept. With the model's constant risk-free rate, subtracting that rate from both series leaves the slope unchanged. CAPM uses the annual risk-free rate plus beta times the forecast SPY excess return. Expected alpha is the independent forecast less the CAPM return. The covariance matrix uses monthly sample covariance multiplied by 12 and follows the exact order in `annual_covariance.tickers`.

The app consumes `benchmark_expected_return` when it builds the portfolio return target. The wrappers `return_history`, `estimates`, and `annual_covariance` are proposed interfaces for the team's data and optimization adapters. The optimizer can join `estimates` by ticker and copy `forecast_return`, `capm_return`, and `beta` into each applicable `weights` row for Detailed Holdings. Expected alpha informs the optimizer. Its constraints and signed weights determine long, short, or flat positions.

[Universal integration contracts](https://github.com/ryan15359350604-hue/AI-Portfolio-Manager/blob/main/universal_streamlit/MODEL_CONTRACTS.md)
