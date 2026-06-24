"""Small Unscented Kalman Filter core used by the paper evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class FilterProblem:
    """Transition/observation model and additive covariance terms."""

    fT: Callable
    fO: Callable
    Sigma_s: np.ndarray
    Sigma_o: np.ndarray


class UnscentedKalmanFilter:
    """Two-dimensional UKF with non-negative square-root sigma weights."""

    def __init__(self, mu, Sigma, lambda_: float = 2.0) -> None:
        self.mu = np.asarray(mu, dtype=np.float64)
        self.Sigma = np.asarray(Sigma, dtype=np.float64)
        self.lambda_ = float(lambda_)
        self.n = len(self.mu)
        self.eigenvalue_log: list[float] = []

    def unscented_transform(self, mu, Sigma, f, lambda_, f_batch=None):
        """Return transformed mean/covariance plus source/transformed sigma points."""
        n = len(mu)
        w = np.full(2 * n + 1, 1.0 / (2.0 * (n + lambda_)))
        w[0] = lambda_ / (lambda_ + n)
        assert np.all(w >= 0), (
            f"Negative weights not compatible with square-root trick (check lambda_={lambda_})"
        )

        Sigma_sym = (Sigma + Sigma.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(Sigma_sym)
        self.eigenvalue_log.extend(eigvals.tolist())
        floor = 1e-5
        eigvals = np.where(eigvals < floor, floor, eigvals)
        s = eigvecs @ np.diag(np.sqrt(eigvals))

        sigma_points = [mu.copy()]
        for i in range(n):
            sigma_points.append(mu + np.sqrt(n + lambda_) * s[:, i])
            sigma_points.append(mu - np.sqrt(n + lambda_) * s[:, i])

        if f_batch is not None:
            sigma_points_prime = f_batch(sigma_points)
        else:
            sigma_points_prime = [f(sp) for sp in sigma_points]

        sigma_points_prime = np.column_stack(sigma_points_prime)
        sigma_points = np.column_stack(sigma_points)

        mu_prime = sigma_points_prime @ np.diag(w.reshape(-1))
        mu_prime = np.sum(mu_prime, axis=1).reshape(-1)

        diff = sigma_points_prime - mu_prime[:, np.newaxis]
        scaled_diff = diff @ np.diag(np.sqrt(w.reshape(-1)))
        Sigma_prime = scaled_diff @ scaled_diff.T
        return mu_prime, Sigma_prime, sigma_points, sigma_points_prime, w

    def update(self, problem: FilterProblem, action, observation):
        """Run one UKF predict/update step."""
        mu_p, Sigma_p, _sigma_points_p, _sigma_points_prime_p, w = self.unscented_transform(
            self.mu,
            self.Sigma,
            lambda s: problem.fT(s, action),
            self.lambda_,
        )
        Sigma_p = Sigma_p + problem.Sigma_s
        Sigma_p = (Sigma_p + Sigma_p.T) / 2.0

        mu_o, Sigma_o, sigma_points_o, sigma_points_prime_o, w = self.unscented_transform(
            mu_p,
            Sigma_p,
            None,
            self.lambda_,
            f_batch=problem.fO,
        )
        Sigma_o = Sigma_o + problem.Sigma_o
        Sigma_o = (Sigma_o + Sigma_o.T) / 2.0

        p_diff = sigma_points_o - mu_p[:, np.newaxis]
        scaled_p_diff = p_diff @ np.diag(np.sqrt(w.reshape(-1)))

        o_diff = sigma_points_prime_o - mu_o[:, np.newaxis]
        scaled_o_diff = o_diff @ np.diag(np.sqrt(w.reshape(-1)))

        Sigma_po = scaled_p_diff @ scaled_o_diff.T

        K = Sigma_po @ np.linalg.inv(Sigma_o)
        self.mu = mu_p + K @ (observation - mu_o)
        self.Sigma = Sigma_p - K @ Sigma_o @ K.T
        self.Sigma = (self.Sigma + self.Sigma.T) / 2.0
        return self.mu.copy(), self.Sigma.copy()
