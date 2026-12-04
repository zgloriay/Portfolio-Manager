"""Lecture 5 constrained mean–variance optimizer for Universal."""

import math
from statistics import NormalDist

import numpy as np
from scipy.optimize import minimize

from .return_risk import PORTFOLIO_BENCHMARK, TRADING_DAYS, _finite_number

RETURN_BASIS = "annual_nominal_base_currency"
TOLERANCE = 1e-7


def _solve(means, covariance, cash_rate, aversion, target, risk, allow_short):
    size = len(means)
    identity = np.eye(size)
    # One unit of additional cash collateral per unit short, plus segregated proceeds.
    exposure = np.concatenate((identity, -identity), axis=1) if allow_short else identity
    premiums = (means - cash_rate) @ exposure
    dimension = len(premiums)
    horizon, var_limit, es_limit, confidence = risk
    normal = NormalDist()
    z_score = normal.inv_cdf(confidence)
    tail = np.sqrt(horizon) * np.array([z_score, normal.pdf(z_score) / (1 - confidence)])
    risk_limits = np.array([var_limit, es_limit])

    def annual_return(x):
        return cash_rate + premiums @ x

    def statistics(x):
        weights = exposure @ x
        variance = max(float(weights @ covariance @ weights), 0.0)
        gradient = exposure.T @ covariance @ weights
        return variance, gradient

    def loss(x):
        variance, _ = statistics(x)
        return tail * math.sqrt(variance) - horizon * annual_return(x)

    def utility_cost(x):
        variance, _ = statistics(x)
        return aversion * variance / 2 - annual_return(x)

    def utility_gradient(x):
        _, gradient = statistics(x)
        return aversion * gradient - premiums

    def margins(x):
        return np.r_[1 - x.sum(), annual_return(x) - target, risk_limits - loss(x)]

    def margin_gradient(x):
        variance, gradient = statistics(x)
        sigma_gradient = gradient / math.sqrt(variance) if variance > 0 else np.zeros(dimension)
        risk_gradient = horizon * premiums - tail[:, None] * sigma_gradient
        return np.vstack([-np.ones(dimension), premiums, risk_gradient])

    if cash_rate + max(0.0, float(premiums.max())) < target - TOLERANCE:
        return {"status": "infeasible", "message": "The funded portfolio cannot reach the return floor."}

    # First minimize a common violation of the return and risk constraints.
    # The funding constraint remains hard while finding a feasible starting point.
    bounds = [(0, 1)] * dimension
    zero = np.zeros(dimension)
    initial_slack = max(0.0, -float(margins(zero)[1:].min()))

    def relaxed(y):
        return margins(y[:-1]) + y[-1] * np.array([0, 1, 1, 1])

    def relaxed_gradient(y):
        return np.column_stack([margin_gradient(y[:-1]), [0, 1, 1, 1]])

    options = {"ftol": 1e-12, "maxiter": 1000}
    phase = minimize(
        lambda y: y[-1], np.r_[zero, initial_slack], method="SLSQP",
        jac=lambda y: np.r_[zero, 1], bounds=[*bounds, (0, None)],
        constraints={"type": "ineq", "fun": relaxed, "jac": relaxed_gradient},
        options=options,
    )
    if not phase.success or relaxed(phase.x).min() < -TOLERANCE:
        return {"status": "error", "message": "The solver could not verify feasibility."}
    if margins(phase.x[:-1]).min() < -TOLERANCE:
        return {"status": "infeasible", "message": "No funded portfolio meets the return floor and both risk limits."}

    optimum = minimize(
        utility_cost, phase.x[:-1], method="SLSQP", jac=utility_gradient, bounds=bounds,
        constraints={"type": "ineq", "fun": margins, "jac": margin_gradient},
        options=options,
    )
    if not optimum.success or margins(optimum.x).min() < -TOLERANCE:
        return {"status": "error", "message": "The solver did not verify an optimal feasible allocation."}

    weights = exposure @ optimum.x
    volatility = math.sqrt(statistics(optimum.x)[0])
    var, es = np.maximum(loss(optimum.x), 0)
    return {
        "status": "ok", "weights": weights, "expected_return": float(annual_return(optimum.x)),
        "volatility": volatility, "var": float(var), "es": float(es),
        "utility": float(-utility_cost(optimum.x)),
    }


def run(payload: dict) -> dict:
    """Recompute the return floor from the latest model outputs and optimize."""
    results = payload.get("results", {})
    forecasts = results.get("return_risk", {})
    required = results.get("required_return", {})
    if any(item.get("status") != "ok" for item in (forecasts, required)):
        return {"status": "not_connected", "message": "Run return estimates and the required-return model first."}

    try:
        client = payload["client"]
        currency = client["base_currency"]
        if forecasts["currency"] != currency or forecasts["return_basis"] != RETURN_BASIS:
            raise ValueError("Return estimates must be annual nominal rates in the client's base currency.")
        if required.get("currency", currency) != currency or required.get("return_basis", RETURN_BASIS) != RETURN_BASIS:
            raise ValueError("The required return must use the same currency and annual basis.")
        if forecasts["benchmark_ticker"] != PORTFOLIO_BENCHMARK:
            raise ValueError("The return estimates must include the SPY forecast.")
        if _finite_number(client["deployable_wealth"], "Deployable wealth") <= 0:
            return {"status": "infeasible", "message": "No investable wealth remains after the emergency reserve."}

        constraints = payload["constraints"]
        targets = [
            _finite_number(required["required_return"], "Required return"),
            _finite_number(forecasts["benchmark_expected_return"], "SPY expected return"),
        ]
        if constraints.get("use_custom_return_target", False):
            targets.append(_finite_number(constraints.get("desired_return"), "Desired return"))
        target = max(targets)
        cash_rate = _finite_number(payload["market"]["risk_free_rate"], "Cash return")
        aversion = _finite_number(client["risk_aversion"], "Risk aversion")
        risk_inputs = payload["risk"]
        horizon = _finite_number(risk_inputs["horizon_trading_days"], "Risk horizon")
        confidence = _finite_number(risk_inputs["confidence"], "Risk confidence")
        var_limit = _finite_number(risk_inputs["max_var"], "VaR limit")
        es_limit = _finite_number(risk_inputs["max_es"], "Expected shortfall limit")
        if aversion < 0 or not 0.5 < confidence < 1 or horizon <= 0 or min(var_limit, es_limit) < 0:
            raise ValueError("Use nonnegative risk aversion and limits, a positive horizon and valid confidence.")

        matrix = forecasts["annual_covariance"]
        tickers = matrix["tickers"]
        estimates = {row["ticker"]: row for row in forecasts["estimates"]}
        reviewed = set(payload["market"]["reviewed_tickers"])
        if not tickers or len(set(tickers)) != len(tickers) or set(tickers) != set(estimates) or set(tickers) != reviewed:
            raise ValueError("Reviewed tickers, return estimates and covariance rows must match.")
        covariance = np.asarray(matrix["values"], dtype=float)
        if covariance.shape != (len(tickers), len(tickers)) or not np.isfinite(covariance).all():
            raise ValueError("The covariance matrix must be square, finite and ordered by ticker.")
        if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-10):
            raise ValueError("The covariance matrix must be symmetric.")
        eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
        if eigenvalues[0] < -1e-10:
            raise ValueError("The covariance matrix must be positive semidefinite.")
        covariance = (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T
        means = np.array([_finite_number(estimates[t]["forecast_return"], f"{t} return") for t in tickers])
        if any(estimates[t]["asset_class"] not in {"Equity", "Bond"} for t in tickers):
            raise ValueError("Use Equity and Bond estimates; the optimizer adds cash.")

        result = _solve(
            means, covariance, cash_rate, aversion, target,
            (horizon / TRADING_DAYS, var_limit, es_limit, confidence),
            constraints.get("allow_short", False),
        )
        result["minimum_expected_return"] = target
        if result["status"] != "ok":
            return result

        weights = result.pop("weights")
        positions = [
            {**estimates[ticker], "weight": float(weight)}
            for ticker, weight in zip(tickers, weights)
        ]
        cash = 1 - float(weights.sum())
        short_notional = float(-np.minimum(weights, 0).sum())
        result.update({
            "status": "ok",
            "currency": currency,
            "return_basis": RETURN_BASIS,
            "weights": [*positions, {
                "ticker": f"{currency} cash", "asset_class": "Cash", "weight": max(cash, 0.0),
                "forecast_return": cash_rate, "capm_return": None, "beta": None,
            }],
            "expected_return_display": f"{result['expected_return']:.2%}",
            "sharpe_display": (
                f"{(result['expected_return'] - cash_rate) / result['volatility']:.2f}"
                if result["volatility"] > TOLERANCE else "—"
            ),
            "short_proceeds_weight": short_notional,
            "short_collateral_weight": short_notional,
            "rationale": (
                "Maximizes lecture mean–variance utility under the return floor, funding rules, and normal "
                "VaR and ES limits. Shorts require 100% additional cash collateral. Cash earns the modeled "
                "risk-free rate, including restricted balances. Short-borrow and trading fees are excluded."
            ),
        })
        return result
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
        return {"status": "error", "message": f"Optimization unavailable: {error}"}
