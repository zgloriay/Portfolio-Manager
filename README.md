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
  "bond_ytm": {"IEF": 0.042},
  "adjusted_close": [
    {"date": "2026-11-02", "AAPL": 100.00, "^GSPC": 6000.00, "SPY": 600.00, "IEF": 94.00},
    {"date": "2026-11-03", "AAPL": 101.40, "^GSPC": 6040.00, "SPY": 604.10, "IEF": 94.20}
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

## Mean–variance optimization

`universal_streamlit/models/optimization.py` is the adapter the connected AI calls for portfolio weights. It uses Lecture 5's mean–variance utility from slides 14/33 and 25/33: expected portfolio return minus one-half of client risk aversion times portfolio variance. It takes equity forecasts, bond YTMs and the joint covariance matrix, and adds a cash position.

The solver rebuilds the annual return floor from the latest successful required-return result, SPY forecast and enabled desired return. It enforces VaR and expected shortfall limits under a normal return approximation, with mean scaled by the selected fraction of 252 trading days and volatility scaled by its square root. It returns infeasible when the constraints cannot be met, rather than lowering the target or raising risk limits.

Weights refer to investable wealth after the reserve. When shorts are enabled, the model segregates short-sale proceeds and requires additional cash collateral equal to 100% of short notional. Long purchases plus additional collateral are capped by investable wealth. Cash is modeled at the workspace risk-free rate, including restricted balances. Trading and short-borrow fees are excluded.

Install the dependencies in `universal_streamlit/requirements.txt`. For team integration, copy the adapter to the same location in Universal, add SciPy to the team's requirements, and keep the existing `optimization` tool registration.

## Benchmark comparison

`universal_streamlit/models/benchmark.py` compares the AI portfolio manager's optimized portfolio with the SPY expected return from `return_risk.benchmark_expected_return`. Both rates are annual nominal decimals in the client's base currency. The comparison reports the two rates and the portfolio's expected-return gap versus SPY. A gap of `0.015` means the portfolio's expected return is 1.5 percentage points higher.

If the optimizer supplies a numeric `expected_return`, the adapter uses it. Otherwise it uses the optimizer's signed weights and the asset forecasts. Cash earns its supplied forecast or the workspace risk-free rate. The comparison uses estimates rather than realized performance.

[Universal integration contracts](https://github.com/ryan15359350604-hue/AI-Portfolio-Manager/blob/main/universal_streamlit/MODEL_CONTRACTS.md)
