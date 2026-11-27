"""Posterior precision per rule x tenant cell, and pooled over tenants per rule."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta as beta_dist

from shrinkrank.data import Dataset
from shrinkrank.prior import PriorSet

LEVEL = 0.90
DRAWS = 4000
MC_SEED = 19


@dataclass(frozen=True, eq=False)
class CellPosterior:
    """Beta(alpha + tp, beta + n - tp) for every rule x tenant cell."""

    a: np.ndarray
    b: np.ndarray
    tp: np.ndarray
    n: np.ndarray
    level: float

    @property
    def mean(self) -> np.ndarray:
        return self.a / (self.a + self.b)

    @property
    def lo(self) -> np.ndarray:
        return beta_dist.ppf((1 - self.level) / 2, self.a, self.b)

    @property
    def hi(self) -> np.ndarray:
        return beta_dist.ppf(1 - (1 - self.level) / 2, self.a, self.b)

    @property
    def raw(self) -> np.ndarray:
        """Raw proportion tp / n, NaN where the cell has no alerts."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n > 0, self.tp / np.maximum(self.n, 1), np.nan)


def cell_posteriors(ds: Dataset, priors: PriorSet, level: float = LEVEL) -> CellPosterior:
    counts = ds.cell_counts()
    alpha, beta = priors.alpha_beta()
    return CellPosterior(
        a=alpha[:, None] + counts.tp,
        b=beta[:, None] + counts.n - counts.tp,
        tp=counts.tp,
        n=counts.n,
        level=level,
    )


@dataclass(frozen=True)
class RulePosterior:
    """Alert-weighted pooled precision of one rule over its tenants."""

    mean: float
    lo: float
    hi: float


def rule_posteriors(
    post: CellPosterior, draws: int = DRAWS, seed: int = MC_SEED
) -> list[RulePosterior | None]:
    """Pool each rule's cell posteriors, weighting cells by their alert counts.

    The pooled precision is ``sum_c n_c p_c / sum_c n_c``; its mean is exact and its
    equal-tailed interval comes from independent draws of every cell posterior with a
    fixed seed per rule. A rule without alerts yields None.
    """
    out: list[RulePosterior | None] = []
    for r in range(post.a.shape[0]):
        weights = post.n[r].astype(float)
        total = weights.sum()
        if total == 0:
            out.append(None)
            continue
        active = weights > 0
        w = weights[active] / total
        mean = float(np.sum(w * post.mean[r][active]))
        rng = np.random.default_rng([seed, r])
        sample = rng.beta(post.a[r][active], post.b[r][active], size=(draws, int(active.sum())))
        pooled = sample @ w
        tail = (1 - post.level) / 2
        lo, hi = np.quantile(pooled, [tail, 1 - tail])
        out.append(RulePosterior(mean, float(lo), float(hi)))
    return out
