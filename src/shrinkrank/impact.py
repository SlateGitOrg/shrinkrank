"""Expected wasted analyst minutes per week and the tuning queue."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shrinkrank.data import Dataset
from shrinkrank.posterior import CellPosterior, rule_posteriors


@dataclass(frozen=True)
class QueueRow:
    rank: int
    rule_id: str
    alerts_per_week: float
    raw_non_actionable: float
    eb_non_actionable: float
    eb_lo: float
    eb_hi: float
    median_minutes: float
    wasted: float
    wasted_lo: float
    wasted_hi: float


def wasted_minutes(alerts_per_week: float, non_actionable: float, median_minutes: float) -> float:
    """Alerts per week x non-actionable share x median triage minutes."""
    return alerts_per_week * non_actionable * median_minutes


def tuning_queue(ds: Dataset, post: CellPosterior) -> list[QueueRow]:
    """Rules ordered by expected wasted minutes per week, largest first.

    The non-actionable share is one minus the alert-weighted pooled posterior precision
    of the rule. Its 90% interval scales into an interval on wasted minutes because the
    other two factors are observed. Ties are broken by rule id, so the order is total.
    """
    n_weeks = max(ds.n_weeks, 1)
    n_rule = post.n.sum(axis=1)
    tp_rule = post.tp.sum(axis=1)
    medians = ds.rule_median_minutes()
    pooled = rule_posteriors(post)
    rows: list[QueueRow] = []
    for r, rule_id in enumerate(ds.rules):
        p = pooled[r]
        if p is None:
            continue
        per_week = float(n_rule[r]) / n_weeks
        share = 1.0 - p.mean
        rows.append(
            QueueRow(
                rank=0,
                rule_id=rule_id,
                alerts_per_week=per_week,
                raw_non_actionable=1.0 - float(tp_rule[r]) / float(n_rule[r]),
                eb_non_actionable=share,
                eb_lo=1.0 - p.hi,
                eb_hi=1.0 - p.lo,
                median_minutes=float(medians[r]),
                wasted=wasted_minutes(per_week, share, float(medians[r])),
                wasted_lo=wasted_minutes(per_week, 1.0 - p.hi, float(medians[r])),
                wasted_hi=wasted_minutes(per_week, 1.0 - p.lo, float(medians[r])),
            )
        )
    rows.sort(key=lambda row: (-row.wasted, row.rule_id))
    return [QueueRow(**{**row.__dict__, "rank": i + 1}) for i, row in enumerate(rows)]


def rule_wasted_from_cells(
    ds: Dataset, cell_precision: np.ndarray, counts_n: np.ndarray
) -> np.ndarray:
    """Wasted minutes per week per rule from any per-cell precision estimate.

    Used by the evaluator so raw, pooled and empirical-Bayes estimates are ranked by the
    same formula: weekly volume x alert-weighted non-actionable share x median minutes.
    """
    n_weeks = max(ds.n_weeks, 1)
    medians = ds.rule_median_minutes()
    n_rule = counts_n.sum(axis=1).astype(float)
    safe = np.where(n_rule > 0, n_rule, 1.0)
    share = 1.0 - np.nansum(np.where(counts_n > 0, cell_precision, 0.0) * counts_n, axis=1) / safe
    return (n_rule / n_weeks) * np.where(n_rule > 0, share, 0.0) * medians
