"""Score raw, pooled and empirical-Bayes precision estimates against generator truth.

Cells considered: every rule x tenant cell with at least one alert, except the drift rule,
whose precision is not constant over the period. For each method the evaluator reports
mean squared error, the share of cells whose 90% interval contains the true precision,
the mean interval width, and how well the method's rankings recover ground truth:

* ``top5_rules``: overlap between the five rules the method ranks highest by expected
  wasted minutes per week and the five true highest.
* ``top20_cells``: overlap between the 20 cells the method rates most precise and the 20
  truly most precise cells.

Methods: ``raw`` is tp / n per cell with a Wilson interval; ``global`` gives every cell
the one precision of all alerts; ``rule`` gives every cell its rule's pooled proportion;
both pooled methods use a Jeffreys interval on their pooled counts; ``eb`` is the
empirical-Bayes posterior mean with its equal-tailed credible interval.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm

from shrinkrank.data import Dataset
from shrinkrank.gen import Truth
from shrinkrank.impact import rule_wasted_from_cells
from shrinkrank.posterior import CellPosterior

TOP_RULES = 5
TOP_CELLS = 20
METHODS = ("raw", "global", "rule", "eb")
_LABELS = {
    "raw": "Raw proportion",
    "global": "Global pooling",
    "rule": "Rule pooling",
    "eb": "Empirical Bayes",
}


@dataclass(frozen=True)
class MethodScore:
    method: str
    mse: float
    coverage: float
    mean_width: float
    top_rules_hit: int
    top_cells_hit: int


@dataclass(frozen=True)
class Evaluation:
    level: float
    n_cells: int
    scores: tuple[MethodScore, ...]

    def score(self, method: str) -> MethodScore:
        return next(s for s in self.scores if s.method == method)

    def to_csv(self) -> str:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["method", "mse", "coverage", "mean_width", "top5_rules", "top20_cells", "cells"]
        )
        for s in self.scores:
            writer.writerow(
                [
                    s.method,
                    f"{s.mse:.5f}",
                    f"{s.coverage:.4f}",
                    f"{s.mean_width:.4f}",
                    s.top_rules_hit,
                    s.top_cells_hit,
                    self.n_cells,
                ]
            )
        return out.getvalue()

    def to_markdown(self) -> str:
        pct = int(round(self.level * 100))
        lines = [
            f"Cells scored: {self.n_cells} (rule x tenant cells with alerts, drift rule excluded)",
            "",
            f"| Method | MSE | {pct}% interval coverage | Mean width "
            f"| Top-{TOP_RULES} rules | Top-{TOP_CELLS} cells |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for s in self.scores:
            lines.append(
                f"| {_LABELS[s.method]} | {s.mse:.5f} | {s.coverage * 100:.1f}% "
                f"| {s.mean_width:.3f} | {s.top_rules_hit}/{TOP_RULES} "
                f"| {s.top_cells_hit}/{TOP_CELLS} |"
            )
        return "\n".join(lines) + "\n"


def wilson_interval(tp: np.ndarray, n: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    z = float(norm.ppf(1 - (1 - level) / 2))
    p = tp / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def jeffreys_interval(tp: np.ndarray, n: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    tail = (1 - level) / 2
    a, b = tp + 0.5, n - tp + 0.5
    return beta_dist.ppf(tail, a, b), beta_dist.ppf(1 - tail, a, b)


def _truth_for(ds: Dataset, truth: Truth) -> np.ndarray:
    rows = {r: i for i, r in enumerate(truth.rules)}
    cols = {t: j for j, t in enumerate(truth.tenants)}
    missing = [x for x in ds.rules if x not in rows] + [x for x in ds.tenants if x not in cols]
    if missing:
        raise ValueError(f"truth file does not describe: {', '.join(missing[:5])}")
    ri = [rows[r] for r in ds.rules]
    ci = [cols[t] for t in ds.tenants]
    return truth.precision[np.ix_(ri, ci)]


def _overlap(scores: np.ndarray, truth_scores: np.ndarray, k: int, labels: list[str]) -> int:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], labels[i]))
    true_order = sorted(range(len(truth_scores)), key=lambda i: (-truth_scores[i], labels[i]))
    return len(set(order[:k]) & set(true_order[:k]))


def evaluate(ds: Dataset, post: CellPosterior, truth: Truth) -> Evaluation:
    """Compare the estimators against ``truth`` on the dataset ``ds`` (see module doc)."""
    level = post.level
    true_p = _truth_for(ds, truth)
    counts = ds.cell_counts()
    tp, n = counts.tp, counts.n
    keep = n >= 1
    if truth.drift_rule in ds.rules:
        keep[ds.rules.index(truth.drift_rule), :] = False
    r_idx, t_idx = np.nonzero(keep)
    tp_c, n_c = tp[keep].astype(float), n[keep].astype(float)
    target = true_p[keep]
    labels = [f"{ds.rules[r]}/{ds.tenants[t]}" for r, t in zip(r_idx, t_idx, strict=True)]

    rule_tp = np.broadcast_to(tp.sum(axis=1, keepdims=True), tp.shape)
    rule_n = np.broadcast_to(n.sum(axis=1, keepdims=True), n.shape)
    estimates: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lo, hi = wilson_interval(tp_c, n_c, level)
    estimates["raw"] = (tp_c / n_c, lo, hi)
    g_tp, g_n = np.full_like(tp_c, tp.sum()), np.full_like(n_c, n.sum())
    lo, hi = jeffreys_interval(g_tp, g_n, level)
    estimates["global"] = (g_tp / g_n, lo, hi)
    lo, hi = jeffreys_interval(rule_tp[keep].astype(float), rule_n[keep].astype(float), level)
    estimates["rule"] = (rule_tp[keep] / rule_n[keep], lo, hi)
    estimates["eb"] = (post.mean[keep], post.lo[keep], post.hi[keep])

    # Per-cell estimate grids over all cells with alerts, for the rule-level wasted ranking.
    grids = {
        "raw": np.where(n > 0, tp / np.maximum(n, 1), 0.0),
        "global": np.full(tp.shape, tp.sum() / n.sum()),
        "rule": np.where(rule_n > 0, rule_tp / np.maximum(rule_n, 1), 0.0),
        "eb": post.mean,
    }
    true_wasted = _true_wasted(ds, truth)
    scores = []
    for method in METHODS:
        est, lo, hi = estimates[method]
        wasted = rule_wasted_from_cells(ds, grids[method], n)
        scores.append(
            MethodScore(
                method=method,
                mse=float(np.mean((est - target) ** 2)),
                coverage=float(np.mean((lo <= target) & (target <= hi))),
                mean_width=float(np.mean(hi - lo)),
                top_rules_hit=_overlap(wasted, true_wasted, TOP_RULES, list(ds.rules)),
                top_cells_hit=_overlap(est, target, TOP_CELLS, labels),
            )
        )
    return Evaluation(level=level, n_cells=int(keep.sum()), scores=tuple(scores))


def _true_wasted(ds: Dataset, truth: Truth) -> np.ndarray:
    rows = {r: i for i, r in enumerate(truth.rules)}
    return np.array([truth.wasted_per_week[rows[r]] for r in ds.rules])
