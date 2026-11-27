import numpy as np

from shrinkrank.data import build_dataset
from shrinkrank.impact import rule_wasted_from_cells, tuning_queue, wasted_minutes
from shrinkrank.posterior import cell_posteriors
from shrinkrank.prior import fit_priors


def test_wasted_minutes_formula():
    assert wasted_minutes(40.0, 0.25, 12.0) == 120.0


def _twin_rules():
    """R_b and R_a carry identical data, so only the rule id can order them."""
    rule, tenant, disp, minutes = [], [], [], []
    for r in ("R_b", "R_a", "R_c"):
        for t in ("T1", "T2", "T3", "T4"):
            for i in range(10):
                rule.append(r)
                tenant.append(t)
                disp.append("tp" if i < (7 if r != "R_c" else 2) else "fp")
                minutes.append(6.0)
    count = len(rule)
    return build_dataset(
        [f"A{i}" for i in range(count)], rule, tenant,
        [1767571200 + 60 * i for i in range(count)], disp, minutes,
    )  # fmt: skip


def test_ties_are_broken_by_rule_id():
    ds = _twin_rules()
    rows = tuning_queue(ds, cell_posteriors(ds, fit_priors(ds)))
    assert [r.rule_id for r in rows] == ["R_c", "R_a", "R_b"]
    assert rows[1].wasted == rows[2].wasted
    assert [r.rank for r in rows] == [1, 2, 3]


def test_queue_row_fields_are_consistent(ds, post):
    rows = tuning_queue(ds, post)
    assert len(rows) == len(ds.rules)
    for row in rows:
        assert row.wasted_lo <= row.wasted <= row.wasted_hi
        assert row.eb_lo <= row.eb_non_actionable <= row.eb_hi
        assert (
            abs(row.wasted - row.alerts_per_week * row.eb_non_actionable * row.median_minutes)
            < 1e-6
        )
    assert [r.wasted for r in rows] == sorted((r.wasted for r in rows), reverse=True)


def test_queue_is_identical_across_runs(ds, priors):
    first = tuning_queue(ds, cell_posteriors(ds, priors))
    second = tuning_queue(ds, cell_posteriors(ds, fit_priors(ds)))
    assert first == second


def test_top_five_of_the_queue_equal_the_ground_truth_set(ds, post, truth):
    rows = tuning_queue(ds, post)
    assert {r.rule_id for r in rows[:5]} == set(truth.top_rules)


def test_estimated_wasted_minutes_track_true_wasted_minutes(ds, post, truth):
    rows = {r.rule_id: r for r in tuning_queue(ds, post)}
    for rule in truth.top_rules:
        true_value = truth.wasted_per_week[truth.rules.index(rule)]
        assert abs(rows[rule].wasted - true_value) / true_value < 0.08


def test_rule_wasted_from_cells_matches_hand_calculation():
    ds = _twin_rules()
    n = ds.cell_counts().n
    precision = np.full(n.shape, 0.7)
    wasted = rule_wasted_from_cells(ds, precision, n)
    # 40 alerts over one week (all within the first 12 hours), 30% non-actionable, 6 minutes.
    assert np.allclose(wasted, 40 * 0.3 * 6.0)


def test_thin_rule_with_all_false_positives_ranks_below_a_heavy_noisy_rule():
    rule, tenant, disp = [], [], []

    def add(r, t, n, fp):
        for i in range(n):
            rule.append(r)
            tenant.append(t)
            disp.append("fp" if i < fp else "tp")

    for t in ("T1", "T2", "T3", "T4"):
        add("R_heavy", t, 50, 45)  # 180 of 200 alerts are false positives
        add("R_ok", t, 50, 10)
    add("R_thin", "T1", 2, 2)  # 2 of 2 false positives in one tenant
    count = len(rule)
    ds = build_dataset(
        [f"A{i}" for i in range(count)], rule, tenant,
        [1767571200 + 60 * i for i in range(count)], disp, [6.0] * count,
    )  # fmt: skip
    rows = {r.rule_id: r for r in tuning_queue(ds, cell_posteriors(ds, fit_priors(ds)))}
    assert rows["R_thin"].raw_non_actionable == 1.0 > rows["R_heavy"].raw_non_actionable
    assert rows["R_heavy"].rank == 1
    assert rows["R_thin"].rank == 3
