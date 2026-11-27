"""Beta priors fitted by beta-binomial marginal likelihood.

For one rule, tenant ``t`` has ``n_t`` closed alerts of which ``k_t`` are true positives.
With ``p_t ~ Beta(alpha, beta)`` and ``k_t | p_t ~ Binomial(n_t, p_t)`` the counts are
beta-binomial, and ``(alpha, beta)`` is the maximiser of the product of those marginal
probabilities. The optimiser works on ``log alpha, log beta`` with an analytic gradient
and starts from a method-of-moments estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, psi

from shrinkrank.data import Dataset

MIN_TENANTS = 3
_LOG_BOUNDS = (float(np.log(0.05)), float(np.log(5000.0)))


@dataclass(frozen=True)
class BetaPrior:
    alpha: float
    beta: float
    source: str = "rule"  # "rule" or "global"

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def concentration(self) -> float:
        return self.alpha + self.beta


def betabinom_loglik(alpha: float, beta: float, k: np.ndarray, n: np.ndarray) -> float:
    """Sum over tenants of log P(k | n, alpha, beta) for the beta-binomial."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    log_choose = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return float(np.sum(log_choose + betaln(k + alpha, n - k + beta) - betaln(alpha, beta)))


def _neg_loglik_and_grad(theta: np.ndarray, k: np.ndarray, n: np.ndarray):
    alpha, beta = np.exp(theta)
    common = psi(alpha + beta) - psi(n + alpha + beta)
    d_alpha = np.sum(psi(k + alpha) - psi(alpha) + common)
    d_beta = np.sum(psi(n - k + beta) - psi(beta) + common)
    value = -betabinom_loglik(alpha, beta, k, n)
    return value, -np.array([d_alpha * alpha, d_beta * beta])


def moment_start(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Method-of-moments (alpha, beta) from alert-weighted tenant proportions."""
    total = float(n.sum())
    mean = float(np.clip(k.sum() / total, 0.01, 0.99))
    props = k / n
    spread = float(np.sum(n * (props - mean) ** 2) / total)
    binomial_part = mean * (1 - mean) * len(n) / total
    denom = mean * (1 - mean) * (1 - len(n) / total) if total > len(n) else 0.0
    rho = (spread - binomial_part) / denom if denom > 0 else 0.5
    rho = float(np.clip(rho, 1e-3, 0.99))
    kappa = (1 - rho) / rho
    return mean * kappa, (1 - mean) * kappa


def fit_beta_prior(k: np.ndarray, n: np.ndarray, source: str = "rule") -> BetaPrior:
    """Maximum marginal likelihood Beta prior for tenants with counts (k, n).

    Tenants with n = 0 carry no information and are ignored. With no data at all the
    result is the uniform Beta(1, 1).
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    if n.size == 0:
        return BetaPrior(1.0, 1.0, source)
    a0, b0 = moment_start(k, n)
    start = np.clip(np.log([a0, b0]), *_LOG_BOUNDS)
    result = minimize(
        _neg_loglik_and_grad,
        start,
        args=(k, n),
        jac=True,
        method="L-BFGS-B",
        bounds=[_LOG_BOUNDS, _LOG_BOUNDS],
    )
    alpha, beta = np.exp(result.x)
    return BetaPrior(float(alpha), float(beta), source)


@dataclass(frozen=True)
class PriorSet:
    """Per-rule priors plus the global prior used where a rule has too few tenants."""

    rules: tuple[str, ...]
    priors: tuple[BetaPrior, ...]
    global_prior: BetaPrior

    def for_rule(self, rule_id: str) -> BetaPrior:
        return self.priors[self.rules.index(rule_id)]

    def alpha_beta(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([p.alpha for p in self.priors]),
            np.array([p.beta for p in self.priors]),
        )


def rule_prior(
    k: np.ndarray, n: np.ndarray, fallback: BetaPrior, min_tenants: int = MIN_TENANTS
) -> BetaPrior:
    """Prior for one rule from its per-tenant counts, or ``fallback`` if too few tenants."""
    if int((np.asarray(n) > 0).sum()) < min_tenants:
        return fallback
    return fit_beta_prior(k, n, "rule")


def fit_priors(ds: Dataset, min_tenants: int = MIN_TENANTS) -> PriorSet:
    """Fit a Beta prior per rule across tenants; thin rules get the global prior.

    The global prior is fitted the same way over every rule x tenant cell with data.
    """
    counts = ds.cell_counts()
    tp, n = counts.tp, counts.n
    global_prior = fit_beta_prior(tp.ravel(), n.ravel(), "global")
    priors = tuple(rule_prior(tp[r], n[r], global_prior, min_tenants) for r in range(len(ds.rules)))
    return PriorSet(ds.rules, priors, global_prior)
