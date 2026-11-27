"""Before/after precision drift around a change date."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta as beta_dist

from shrinkrank.data import DataError, Dataset

THRESHOLD = 0.95
JEFFREYS = 0.5
_NODES = 600
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_NODES)


@dataclass(frozen=True)
class DriftResult:
    rule_id: str
    change_week: int
    n_before: int
    n_after: int
    raw_before: float
    raw_after: float
    mean_before: float
    mean_after: float
    p_decrease: float
    flagged: bool


def prob_less(a_after: float, b_after: float, a_before: float, b_before: float) -> float:
    """P(X < Y) for independent X ~ Beta(a_after, b_after), Y ~ Beta(a_before, b_before).

    Computed as the integral over u in (0, 1) of F_X(F_Y^{-1}(u)), by Gauss-Legendre
    quadrature, so it is deterministic and needs no sampling.
    """
    u = 0.5 * (_GL_X + 1.0)
    y = beta_dist.ppf(u, a_before, b_before)
    return float(0.5 * np.sum(_GL_W * beta_dist.cdf(y, a_after, b_after)))


def drift_for_rule(
    ds: Dataset,
    rule_id: str,
    change_week: int,
    threshold: float = THRESHOLD,
) -> DriftResult:
    """P(precision after < precision before) for one rule, pooled over tenants.

    Weeks before ``change_week`` form the "before" period, the rest "after". Each period
    is a Beta posterior from the Jeffreys prior Beta(1/2, 1/2) and the period's pooled
    true-positive and total counts. The per-tenant rule prior is not used here: it
    describes one tenant's precision and would act as a far too strong pseudo-sample for a
    count pooled over all tenants.

    Raises ``DataError`` when ``rule_id`` is not in the dataset.
    """
    if rule_id not in ds.rules:
        raise DataError(f"unknown rule {rule_id}")
    r = ds.rules.index(rule_id)
    counts = ds.rule_week_counts()
    before = slice(0, change_week)
    after = slice(change_week, None)
    tp_b, n_b = int(counts.tp[r, before].sum()), int(counts.n[r, before].sum())
    tp_a, n_a = int(counts.tp[r, after].sum()), int(counts.n[r, after].sum())
    a_b, b_b = JEFFREYS + tp_b, JEFFREYS + n_b - tp_b
    a_a, b_a = JEFFREYS + tp_a, JEFFREYS + n_a - tp_a
    p = prob_less(a_a, b_a, a_b, b_b)
    return DriftResult(
        rule_id=rule_id,
        change_week=change_week,
        n_before=n_b,
        n_after=n_a,
        raw_before=tp_b / n_b if n_b else float("nan"),
        raw_after=tp_a / n_a if n_a else float("nan"),
        mean_before=a_b / (a_b + b_b),
        mean_after=a_a / (a_a + b_a),
        p_decrease=p,
        flagged=p > threshold,
    )


def drift_scan(
    ds: Dataset,
    change_week: int,
    rules: list[str] | None = None,
    threshold: float = THRESHOLD,
) -> list[DriftResult]:
    """Drift for the given rules (default all), most likely decreases first."""
    chosen = rules if rules is not None else list(ds.rules)
    results = [drift_for_rule(ds, r, change_week, threshold) for r in chosen]
    results.sort(key=lambda d: (-d.p_decrease, d.rule_id))
    return results
