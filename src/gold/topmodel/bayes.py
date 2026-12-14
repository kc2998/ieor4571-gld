"""Bayesian logistic regression with a Laplace (Gaussian) posterior.

Features are standardized; slopes get a N(0, tau^2) prior and the intercept N(0, 10^2). The MAP fit is the mode; the
inverse Hessian there is the posterior covariance. Predictions average over coefficient uncertainty with the probit
approximation, so an uncertain model gives probabilities pulled toward 0.5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm


def bayes_fit(X: pd.DataFrame, y, tau: float = 1.0) -> dict:
    mu, sd = X.mean(), X.std().replace(0, 1)
    Z = np.c_[np.ones(len(X)), ((X - mu) / sd).values]; yv = np.asarray(y, float)
    pv = np.r_[100.0, np.full(Z.shape[1] - 1, tau ** 2)]
    f = lambda w: -(yv * (Z @ w) - np.logaddexp(0, Z @ w)).sum() + 0.5 * (w ** 2 / pv).sum()
    g = lambda w: -Z.T @ (yv - expit(Z @ w)) + w / pv
    w = minimize(f, np.zeros(Z.shape[1]), jac=g, method="L-BFGS-B").x
    p = expit(Z @ w); H = Z.T @ (Z * (p * (1 - p))[:, None]) + np.diag(1 / pv)
    return {"w": w, "cov": np.linalg.inv(H), "mu": mu, "sd": sd, "cols": list(X.columns)}


def bayes_predict(m: dict, X: pd.DataFrame) -> np.ndarray:
    Z = np.c_[np.ones(len(X)), ((X[m["cols"]] - m["mu"]) / m["sd"]).values]
    var = np.einsum("ij,jk,ik->i", Z, m["cov"], Z)
    return expit((Z @ m["w"]) / np.sqrt(1 + np.pi * var / 8))


def posterior_table(m: dict) -> pd.DataFrame:
    """Posterior mean, 90% interval and P(>0) per coefficient (log odds per 1 SD of the feature)."""
    se = np.sqrt(np.diag(m["cov"]))
    return pd.DataFrame({"mean": m["w"], "lo90": m["w"] - 1.645 * se, "hi90": m["w"] + 1.645 * se,
                         "P(>0)": 1 - norm.cdf(0, m["w"], se)}, index=["intercept"] + m["cols"])
