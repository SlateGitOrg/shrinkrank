import json

import numpy as np

from shrinkrank.gen import N_RULES, N_TENANTS, N_WEEKS, Truth, generate, read_truth, write_truth


def test_generator_is_deterministic_for_a_seed(ds):
    again, _ = generate(19)
    assert again.alert_id == ds.alert_id
    assert np.array_equal(again.closed_ts, ds.closed_ts)
    assert np.array_equal(again.disp, ds.disp)
    assert np.array_equal(again.minutes, ds.minutes)


def test_a_different_seed_gives_different_data(ds):
    other, _ = generate(20)
    assert len(other) != len(ds) or not np.array_equal(other.disp, ds.disp)


def test_dataset_has_the_documented_shape(ds):
    assert len(ds.rules) == N_RULES and len(ds.tenants) == N_TENANTS
    assert ds.n_weeks == N_WEEKS
    assert 38_000 <= len(ds) <= 44_000


def test_many_cells_have_few_alerts(ds):
    n = ds.cell_counts().n
    assert (n <= 5).mean() > 0.25


def test_records_are_time_ordered_with_unique_ids(ds):
    assert np.all(np.diff(ds.closed_ts) >= 0)
    assert len(set(ds.alert_id)) == len(ds)
    assert (ds.minutes >= 0.5).all()


def test_trap_cell_has_two_alerts_both_true_positives(ds, truth):
    r, t = ds.rules.index("R07"), ds.tenants.index("T04")
    counts = ds.cell_counts()
    assert (counts.tp[r, t], counts.n[r, t]) == (2, 2)
    assert truth.precision[r, t] == 0.30


def test_noisy_tenant_runs_the_scanner_rules_at_five_percent(ds, truth):
    t = truth.tenants.index("T13")
    for rule in ("R21", "R22", "R23"):
        r = truth.rules.index(rule)
        assert truth.precision[r, t] == 0.05
        assert 0.4 < np.delete(truth.precision[r], t).mean() < 0.8
        counts = ds.cell_counts()
        assert counts.tp[r, t] / counts.n[r, t] < 0.15


def test_drift_rule_drops_after_week_14_and_the_control_does_not(ds, truth):
    weekly = ds.rule_week_counts()
    r40, r41 = ds.rules.index("R40"), ds.rules.index("R41")
    before = weekly.tp[r40, :14].sum() / weekly.n[r40, :14].sum()
    after = weekly.tp[r40, 14:].sum() / weekly.n[r40, 14:].sum()
    assert abs(before - 0.7) < 0.05 and abs(after - 0.2) < 0.05
    assert truth.precision_after[r41].tolist() == truth.precision[r41].tolist()
    assert (truth.precision_after[r40] == 0.2).all() and (truth.precision[r40] == 0.7).all()


def test_top_five_wasted_rules_are_separated_from_the_sixth_by_twenty_percent(truth):
    order = np.argsort(-truth.wasted_per_week, kind="stable")
    top = {truth.rules[i] for i in order[:5]}
    assert top == set(truth.top_rules) == {"R03", "R11", "R29", "R35", "R52"}
    assert truth.wasted_per_week[order[4]] >= 1.2 * truth.wasted_per_week[order[5]]


def test_true_precision_varies_across_tenants_within_a_rule(truth):
    spread = truth.precision.std(axis=1)
    assert (np.delete(spread, [39, 40]) > 0.03).mean() > 0.9


def test_truth_json_round_trip(tmp_path, truth):
    path = tmp_path / "truth.json"
    write_truth(truth, path)
    loaded = read_truth(path)
    assert isinstance(loaded, Truth)
    assert loaded.top_rules == truth.top_rules and loaded.trap_cell == ("R07", "T04")
    assert np.allclose(loaded.precision, truth.precision, atol=1e-6)
    assert json.loads(path.read_text())["seed"] == 19
