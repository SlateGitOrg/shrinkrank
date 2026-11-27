"""Tenant-specific divergence: which tenants are worse than their peers on a rule.

For each rule x tenant cell with alerts, the rule's Beta prior is refitted on the other
tenants only (leave-one-tenant-out) and the cell's true-positive count is tested in the
lower tail of the resulting beta-binomial. Leaving the tenant out matters: a noisy tenant
that stays in the fit widens its own prior and hides. P-values are then adjusted across
all tested cells with Benjamini-Hochberg.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import betabinom

from shrinkrank.data import Dataset
from shrinkrank.prior import MIN_TENANTS, BetaPrior, fit_beta_prior, fit_priors

ALPHA = 0.05


@dataclass(frozen=True)
class OutlierRow:
    rule_id: str
    tenant_id: str
    tp: int
    n: int
    expected_precision: float
    p_value: float
    p_adjusted: float
    flagged: bool


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (step-up), in the input order."""
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def tenant_outliers(
    ds: Dataset, alpha: float = ALPHA, min_tenants: int = MIN_TENANTS
) -> list[OutlierRow]:
    """Test every rule x tenant cell with alerts; rows sorted by (adjusted p, p, rule, tenant)."""
    counts = ds.cell_counts()
    tp, n = counts.tp, counts.n
    global_prior = fit_priors(ds, min_tenants).global_prior
    cells: list[tuple[int, int]] = []
    p_values: list[float] = []
    expected: list[float] = []
    for r in range(len(ds.rules)):
        active = np.flatnonzero(n[r] > 0)
        for t in active:
            rest = active[active != t]
            prior: BetaPrior = (
                fit_beta_prior(tp[r, rest], n[r, rest], "rule")
                if rest.size >= min_tenants
                else global_prior
            )
            cells.append((r, int(t)))
            expected.append(prior.mean)
            p_values.append(float(betabinom.cdf(tp[r, t], n[r, t], prior.alpha, prior.beta)))
    adjusted = benjamini_hochberg(np.array(p_values))
    rows = [
        OutlierRow(
            rule_id=ds.rules[r],
            tenant_id=ds.tenants[t],
            tp=int(tp[r, t]),
            n=int(n[r, t]),
            expected_precision=expected[i],
            p_value=p_values[i],
            p_adjusted=float(adjusted[i]),
            flagged=bool(adjusted[i] < alpha),
        )
        for i, (r, t) in enumerate(cells)
    ]
    rows.sort(key=lambda row: (row.p_adjusted, row.p_value, row.rule_id, row.tenant_id))
    return rows
