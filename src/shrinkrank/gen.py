"""Seeded synthetic disposition generator with ground-truth precision per cell.

Properties of the synthetic data:

* 60 rules x 25 tenants x 26 weeks. Each rule has its own Beta distribution of
  per-tenant precision, so tenants of one rule differ but share a centre.
* Weekly alert volume per cell is log-normal around a cell rate that multiplies a rule
  scale, a tenant scale and cell noise. Many cells see zero to five alerts in half a year.
* Triage minutes are log-normal with a rule-specific median.
* Of the non-true-positive alerts, a rule-specific share is benign true positives.

Planted patterns (all with documented truth):

* R07 in T04 has exactly two alerts, both true positives, while its true precision is 0.30.
* T13 runs a scanner that makes R21, R22 and R23 noisy there (true precision 0.05
  against a rule mean of 0.6).
* R40 drops from precision 0.7 to 0.2 from week 14; R41 is an unchanged control.
* Five rules (R03, R11, R29, R35, R52) carry the most wasted analyst minutes, and the
  sixth is at least 20% below the fifth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shrinkrank.data import SECONDS_PER_WEEK, Dataset

DEFAULT_SEED = 19
N_RULES, N_TENANTS, N_WEEKS = 60, 25, 26
ORIGIN_TS = 1767571200  # 2026-01-05 00:00:00 UTC, a Monday
CHANGE_WEEK = 14
TRAP_CELL = ("R07", "T04")
TRAP_WEEKS = (5, 17)
TRAP_TRUE_PRECISION = 0.30
NOISY_TENANT = "T13"
NOISY_RULES = ("R21", "R22", "R23")
NOISY_TRUE_PRECISION = 0.05
DRIFT_RULE, CONTROL_RULE = "R40", "R41"
DRIFT_BEFORE, DRIFT_AFTER = 0.7, 0.2
TOP_RULES = ("R03", "R11", "R29", "R35", "R52")

_WEEKLY_SIGMA = 0.6
_BASE_RATE_SCALE = 0.43
_TOP_RATE_BOOST = 5.0
_BUSY_RULE_RATE = 2.2  # per cell per week for the drift rule and its control
_NOISY_CELL_RATE = 3.5


@dataclass(frozen=True)
class Truth:
    """Ground truth for a generated dataset."""

    seed: int
    rules: tuple[str, ...]
    tenants: tuple[str, ...]
    origin_ts: int
    precision: np.ndarray  # [rule, tenant]; the "before" value for the drift rule
    precision_after: np.ndarray  # equals ``precision`` except for the drift rule
    wasted_per_week: np.ndarray  # [rule], true wasted analyst minutes per week
    top_rules: tuple[str, ...]
    change_week: int
    drift_rule: str
    control_rule: str
    trap_cell: tuple[str, str]
    noisy_tenant: str
    noisy_rules: tuple[str, ...]

    def to_json(self) -> dict:
        return {
            "seed": self.seed,
            "rules": list(self.rules),
            "tenants": list(self.tenants),
            "origin_ts": self.origin_ts,
            "precision": np.round(self.precision, 6).tolist(),
            "precision_after": np.round(self.precision_after, 6).tolist(),
            "wasted_per_week": np.round(self.wasted_per_week, 4).tolist(),
            "top_rules": list(self.top_rules),
            "change_week": self.change_week,
            "drift_rule": self.drift_rule,
            "control_rule": self.control_rule,
            "trap_cell": list(self.trap_cell),
            "noisy_tenant": self.noisy_tenant,
            "noisy_rules": list(self.noisy_rules),
        }

    @classmethod
    def from_json(cls, raw: dict) -> Truth:
        return cls(
            seed=int(raw["seed"]),
            rules=tuple(raw["rules"]),
            tenants=tuple(raw["tenants"]),
            origin_ts=int(raw["origin_ts"]),
            precision=np.array(raw["precision"], dtype=float),
            precision_after=np.array(raw["precision_after"], dtype=float),
            wasted_per_week=np.array(raw["wasted_per_week"], dtype=float),
            top_rules=tuple(raw["top_rules"]),
            change_week=int(raw["change_week"]),
            drift_rule=raw["drift_rule"],
            control_rule=raw["control_rule"],
            trap_cell=(raw["trap_cell"][0], raw["trap_cell"][1]),
            noisy_tenant=raw["noisy_tenant"],
            noisy_rules=tuple(raw["noisy_rules"]),
        )


def write_truth(truth: Truth, path: str | Path) -> None:
    Path(path).write_text(json.dumps(truth.to_json(), indent=1) + "\n", encoding="utf-8")


def read_truth(path: str | Path) -> Truth:
    return Truth.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def generate(seed: int = DEFAULT_SEED) -> tuple[Dataset, Truth]:
    """Generate the dataset and its ground truth for ``seed``."""
    rng = np.random.default_rng(seed)
    rules = tuple(f"R{i + 1:02d}" for i in range(N_RULES))
    tenants = tuple(f"T{j + 1:02d}" for j in range(N_TENANTS))
    ri = {r: i for i, r in enumerate(rules)}
    ti = {t: j for j, t in enumerate(tenants)}

    # Rule level parameters.
    mean_p = rng.uniform(0.35, 0.92, N_RULES)
    kappa = np.clip(np.exp(rng.normal(np.log(6.0), 0.35, N_RULES)), 3.0, 15.0)
    btp_share = rng.beta(2.0, 3.0, N_RULES)
    median_min = np.exp(rng.normal(np.log(9.0), 0.5, N_RULES))
    rule_scale = np.exp(rng.normal(0.0, 0.3, N_RULES))
    tenant_scale = np.exp(rng.normal(0.0, 0.6, N_TENANTS))
    cell_noise = np.exp(rng.normal(0.0, 0.5, (N_RULES, N_TENANTS)))
    rate = _BASE_RATE_SCALE * rule_scale[:, None] * tenant_scale[None, :] * cell_noise

    top = [ri[r] for r in TOP_RULES]
    mean_p[top], kappa[top], median_min[top] = 0.25, 8.0, 30.0
    rate[top] = (
        _BASE_RATE_SCALE * _TOP_RATE_BOOST * tenant_scale[None, :] * np.exp(cell_noise[top] - 1)
    )
    for r in (ri["R07"],):
        mean_p[r], kappa[r] = 0.45, 6.0
    for rule in NOISY_RULES:
        mean_p[ri[rule]], kappa[ri[rule]] = 0.6, 30.0
    for rule in (DRIFT_RULE, CONTROL_RULE):
        mean_p[ri[rule]], kappa[ri[rule]], median_min[ri[rule]] = 0.7, 8.0, 9.0
        rate[ri[rule]] = _BUSY_RULE_RATE
    for rule in NOISY_RULES:
        rate[ri[rule], ti[NOISY_TENANT]] = _NOISY_CELL_RATE

    # Per cell true precision, then planted overrides.
    a_rule, b_rule = mean_p * kappa, (1 - mean_p) * kappa
    precision = rng.beta(a_rule[:, None], b_rule[:, None], (N_RULES, N_TENANTS))
    precision[ri[TRAP_CELL[0]], ti[TRAP_CELL[1]]] = TRAP_TRUE_PRECISION
    for rule in NOISY_RULES:
        precision[ri[rule], ti[NOISY_TENANT]] = NOISY_TRUE_PRECISION
    precision[ri[DRIFT_RULE]] = DRIFT_BEFORE
    precision_after = precision.copy()
    precision_after[ri[DRIFT_RULE]] = DRIFT_AFTER

    # Weekly volumes.
    volume = np.rint(
        rng.lognormal(np.log(rate)[:, :, None], _WEEKLY_SIGMA, (N_RULES, N_TENANTS, N_WEEKS))
    )
    volume = volume.astype(np.int64)
    trap = (ri[TRAP_CELL[0]], ti[TRAP_CELL[1]])
    volume[trap] = 0
    volume[trap[0], trap[1], list(TRAP_WEEKS)] = 1

    # Per week precision, ground-truth wasted minutes.
    weeks = np.arange(N_WEEKS)
    p_week = np.where(
        (weeks >= CHANGE_WEEK)[None, None, :], precision_after[:, :, None], precision[:, :, None]
    )
    wasted = (volume * (1 - p_week)).sum(axis=(1, 2)) * median_min / N_WEEKS

    # One record per alert.
    rr, tt, ww = (np.repeat(a.ravel(), volume.ravel()) for a in np.indices(volume.shape))
    total = rr.size
    p_alert = p_week[rr, tt, ww]
    is_tp = rng.random(total) < p_alert
    is_btp = ~is_tp & (rng.random(total) < btp_share[rr])
    disp = np.where(is_tp, 0, np.where(is_btp, 1, 2)).astype(np.int8)
    trap_rows = (rr == trap[0]) & (tt == trap[1])
    disp[trap_rows] = 0
    minutes = np.round(np.maximum(rng.lognormal(np.log(median_min[rr]), 0.5), 0.5), 1)
    offset = rng.integers(0, SECONDS_PER_WEEK, total)
    ts = ORIGIN_TS + ww * SECONDS_PER_WEEK + offset
    order = np.lexsort((np.arange(total), ts))
    ds = Dataset(
        alert_id=tuple(f"A{i + 1:06d}" for i in range(total)),
        rule_idx=rr[order],
        tenant_idx=tt[order],
        closed_ts=ts[order].astype(np.int64),
        disp=disp[order],
        minutes=minutes[order],
        rules=rules,
        tenants=tenants,
        origin_ts=ORIGIN_TS,
    )
    ranked = sorted(range(N_RULES), key=lambda r: (-wasted[r], rules[r]))
    truth = Truth(
        seed=seed,
        rules=rules,
        tenants=tenants,
        origin_ts=ORIGIN_TS,
        precision=precision,
        precision_after=precision_after,
        wasted_per_week=wasted,
        top_rules=tuple(sorted(rules[r] for r in ranked[:5])),
        change_week=CHANGE_WEEK,
        drift_rule=DRIFT_RULE,
        control_rule=CONTROL_RULE,
        trap_cell=TRAP_CELL,
        noisy_tenant=NOISY_TENANT,
        noisy_rules=NOISY_RULES,
    )
    return ds, truth
