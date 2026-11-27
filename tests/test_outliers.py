import numpy as np
from scipy.stats import betabinom

from shrinkrank.data import build_dataset
from shrinkrank.outliers import benjamini_hochberg, tenant_outliers
from shrinkrank.prior import fit_beta_prior


def test_benjamini_hochberg_matches_hand_computed_values():
    # m = 4: sorted p .005 .01 .03 .04 -> scaled .02 .02 .04 .04; monotone minima keep them.
    adjusted = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.005]))
    assert np.allclose(adjusted, [0.02, 0.04, 0.04, 0.02])


def test_benjamini_hochberg_enforces_monotonicity_and_caps_at_one():
    # Scaled values .09, .0465, .5: the step-up minimum pulls the first down to .0465.
    assert np.allclose(benjamini_hochberg(np.array([0.03, 0.031, 0.5])), [0.0465, 0.0465, 0.5])
    assert np.allclose(benjamini_hochberg(np.array([0.9, 0.95, 0.99])), [0.99, 0.99, 0.99])
    assert np.allclose(
        benjamini_hochberg(np.array([0.02, 0.5, 0.045, 0.9])), [0.08, 2 / 3, 0.09, 0.9]
    )
    assert benjamini_hochberg(np.array([])).size == 0


def test_adjusted_p_values_never_fall_below_raw_p_values():
    p = np.random.default_rng(1).random(200) ** 3
    assert np.all(benjamini_hochberg(p) >= p - 1e-15)


def test_t13_is_flagged_for_the_scanner_rules_with_few_other_flags(outlier_rows):
    flagged = {(r.rule_id, r.tenant_id) for r in outlier_rows if r.flagged}
    assert {("R21", "T13"), ("R22", "T13"), ("R23", "T13")} <= flagged
    others = flagged - {("R21", "T13"), ("R22", "T13"), ("R23", "T13")}
    assert len(others) <= 2


def test_the_trap_cell_is_not_an_outlier(outlier_rows):
    trap = next(r for r in outlier_rows if (r.rule_id, r.tenant_id) == ("R07", "T04"))
    assert (trap.tp, trap.n) == (2, 2) and not trap.flagged and trap.p_value == 1.0


def test_rows_are_sorted_and_every_cell_with_alerts_is_tested(ds, outlier_rows):
    keys = [(r.p_adjusted, r.p_value, r.rule_id, r.tenant_id) for r in outlier_rows]
    assert keys == sorted(keys)
    assert len(outlier_rows) == int((ds.cell_counts().n > 0).sum())


def test_outliers_are_identical_across_runs(ds, outlier_rows):
    assert tenant_outliers(ds) == outlier_rows


def _bad_tenant_dataset():
    """Eight tenants near 60% precision and one at 3 of 40."""
    rng = np.random.default_rng(2)
    rule, tenant, disp = [], [], []
    for j in range(9):
        tp = 3 if j == 8 else int(rng.binomial(40, 0.6))
        for i in range(40):
            rule.append("R1")
            tenant.append(f"T{j}")
            disp.append("tp" if i < tp else "fp")
    count = len(rule)
    return build_dataset(
        [f"A{i}" for i in range(count)], rule, tenant,
        [1767571200 + i for i in range(count)], disp, [4.0] * count,
    )  # fmt: skip


def test_leave_one_out_prior_exposes_a_tenant_that_a_full_fit_would_hide():
    ds = _bad_tenant_dataset()
    counts = ds.cell_counts()
    tp, n = counts.tp[0].astype(float), counts.n[0].astype(float)
    row = next(r for r in tenant_outliers(ds) if r.tenant_id == "T8")
    full = fit_beta_prior(tp, n)
    p_full = float(betabinom.cdf(tp[8], n[8], full.alpha, full.beta))
    assert row.p_value < p_full / 100
    assert row.flagged and row.expected_precision > 0.5


def test_a_rule_with_two_tenants_is_tested_against_the_global_prior():
    rows = tenant_outliers(_two_tenant_dataset())
    assert len(rows) == 3 and all(0.0 <= r.p_value <= 1.0 for r in rows)
    assert len({round(r.expected_precision, 12) for r in rows}) == 1  # the one global prior


def _two_tenant_dataset():
    rule = ["R1"] * 6 + ["R2"] * 6
    tenant = ["T1"] * 3 + ["T2"] * 3 + ["T1"] * 6
    disp = ["tp", "tp", "fp", "fp", "fp", "fp", "tp", "tp", "tp", "tp", "fp", "fp"]
    return build_dataset(
        [f"A{i}" for i in range(12)], rule, tenant,
        [1767571200 + i for i in range(12)], disp, [1.0] * 12,
    )  # fmt: skip
