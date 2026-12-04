# Universal portfolio return forecasts

The return and risk adapter in `universal_streamlit/models/return_risk.py` follows the input shapes and daily CAPM calculation in [Ryan's PROJECT.ipynb](https://github.com/ryan15359350604-hue/AI-Portfolio-Manager/blob/14d8d798f928aee006865325dbf1fc9213d2581c/PROJECT.ipynb). It uses pandas and NumPy, which Universal already lists as dependencies.

## Inputs

`forecast_equities(assets, benchmark, rf, spy)` accepts the notebook's date-indexed inputs: a wide DataFrame of daily adjusted closes with ticker columns, a one-column `^GSPC` price DataFrame or Series, and a Series of annual risk-free rates as decimals. The adapter also takes a separate SPY adjusted-close Series for Universal's portfolio return threshold.

For Streamlit, `run(payload)` reads `client.base_currency`, `market.reviewed_tickers`, and `results.market_data`. The proposed JSON encoding of the notebook's pandas inputs is:

```json
{
  "status": "ok",
  "currency": "USD",
  "risk_free_currency": "USD",
  "asset_classes": {"AAPL": "Equity", "IEF": "Bond"},
  "bond_ytm": {"IEF": 0.042, "AGG": 0.044},
  "adjusted_close": [
    {"date": "2026-11-02", "AAPL": 100.00, "^GSPC": 6000.00, "SPY": 600.00, "IEF": 94.00, "AGG": 100.00},
    {"date": "2026-11-03", "AAPL": 101.40, "^GSPC": 6040.00, "SPY": 604.10, "IEF": 94.20, "AGG": 100.10}
  ],
  "risk_free_rates": [
    {"date": "2026-11-02", "rate": 0.042},
    {"date": "2026-11-03", "rate": 0.041}
  ]
}
```

The rows are illustrative. Supply a meaningful daily estimation sample with one row per date and at least three matched CAPM return observations. Prices and risk-free rates must use the client's base currency. Ryan's DGS3 series is in USD, so a CAD run needs CAD-converted prices and a CAD risk-free series. The adapter takes the latest dated rate on or before its shared cutoff and uses the dated series in the beta regression. For bonds, supply an annual decimal YTM for each selected ticker as of the forecast date. For a bond ETF, use the issuer's portfolio YTM. The YTM is the bond's baseline annual return under the stated hold-to-maturity assumption for individual bonds and a flat-yield approximation for bond ETFs. An unhedged foreign bond's baseline assumes unchanged FX. Historical adjusted prices still need to be converted to the client's base currency for risk estimation. A bond-only selection needs SPY prices and bond inputs. The risk-free series and `^GSPC` prices are needed for equity CAPM.

## Inputs to optimization

The adapter annualizes daily arithmetic mean returns and sample covariance by 252. It estimates beta from the daily asset excess return on the daily market excess return, dividing the annual risk-free rate series by 252. CAPM uses the latest annual risk-free rate and the annualized `^GSPC` return. Expected alpha is the separate equity forecast less the CAPM return.

- `benchmark_expected_return` is the annualized SPY total-return forecast Universal uses in its portfolio minimum-return target.
- `capm_market_expected_return` is the annualized `^GSPC` price-index return used in CAPM, following the notebook.
- `estimates` is a list of records such as `{"ticker":"AAPL","asset_class":"Equity","forecast_return":0.10,"capm_return":0.09,"beta":1.2,"expected_alpha":0.01}`.
- Bond rows use YTM as `forecast_return` and return null for `capm_return`, `beta`, and `expected_alpha`.
- `annual_covariance` contains `tickers` and a square matrix of `values` in the same order. For mixed portfolios the matrix includes equity–bond cross-covariances from a common daily price sample.

The `estimates` records preserve Universal's holdings field names. The optimizer can join them by ticker and copy `forecast_return`, `capm_return`, and `beta` into its `weights` rows for Detailed Holdings. The optimizer assigns signed weights subject to the portfolio constraints. The team market-data adapter still needs to provide the documented JSON fields.

## Benchmark comparison

`universal_streamlit/models/benchmark.py` powers Universal's Calculate benchmark comparison action. It reads the optimizer's signed weights and compares the portfolio with 100% SPY and a fixed 60% SPY / 40% AGG benchmark. Include AGG adjusted prices and `bond_ytm.AGG` in market data even when AGG is outside the reviewed universe. AGG is a comparison proxy and enters the optimizer only if selected.

The comparison reports annual expected return, annualized volatility, and the expected-return gap versus SPY. Expected returns reuse the portfolio forecasts and the two benchmark assumptions. Volatility uses daily returns over one sample ending no later than the forecast cutoff, with static weights and cash modeled at zero daily volatility. The cash return uses its supplied forecast or the workspace risk-free assumption. Results exclude trading costs and short-borrow fees, and are a model comparison rather than a historical account backtest.

[Universal integration contracts](https://github.com/ryan15359350604-hue/AI-Portfolio-Manager/blob/main/universal_streamlit/MODEL_CONTRACTS.md)
