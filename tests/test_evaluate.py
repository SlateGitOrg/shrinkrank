import numpy as np
import pytest

from shrinkrank.evaluate import evaluate, jeffreys_interval, wilson_interval


@pytest.fixture(scope="module")
def result(ds, post, truth):
    return evaluate(ds, post, truth)


def test_empirical_bayes_mse_is_at_most_seventy_percent_of_raw(result):
    assert result.score("eb").mse <= 0.7 * result.score("raw").mse


def test_empirical_bayes_beats_both_pooled_baselines_on_error(result):
    assert result.score("eb").mse < result.score("rule").mse < result.score("global").mse


def test_credible_intervals_cover_truth_in_85_to_95_percent_of_cells(result):
    assert 0.85 <= result.score("eb").coverage <= 0.95


def test_pooled_intervals_are_badly_overconfident(result):
    assert result.score("global").coverage < 0.05
    assert result.score("rule").coverage < 0.30


def test_drift_rule_cells_are_excluded(ds, result):
    counts = ds.cell_counts()
    r40 = ds.rules.index("R40")
    assert result.n_cells == int((counts.n >= 1).sum() - (counts.n[r40] >= 1).sum())


def test_trap_cell_is_not_among_the_top_ten_posterior_cells(ds, post):
    r, t = ds.rules.index("R07"), ds.tenants.index("T04")
    order = np.argsort(-post.mean.ravel(), kind="stable")[:10]
    assert r * len(ds.tenants) + t not in order
    assert post.raw[r, t] == 1.0 and post.mean[r, t] < 0.7


def test_empirical_bayes_recovers_more_of_the_most_precise_cells(result):
    assert result.score("eb").top_cells_hit > result.score("raw").top_cells_hit
    assert result.score("eb").top_rules_hit == 5


def test_markdown_and_csv_outputs(result):
    md = result.to_markdown()
    assert md.count("\n| ") == 5 and "Empirical Bayes" in md and "90% interval coverage" in md
    lines = result.to_csv().strip().splitlines()
    assert lines[0].startswith("method,mse,coverage") and len(lines) == 5
    assert lines[4].startswith("eb,")


def test_wilson_interval_hand_value():
    # 10 of 20 at 90%: z = 1.6449, z^2 = 2.7055; half width =
    # z * sqrt(0.25/20 + z^2/1600) / (1 + z^2/20) = 1.6449 * 0.11912 / 1.13527 = 0.17259.
    lo, hi = wilson_interval(np.array([10.0]), np.array([20.0]), 0.90)
    assert lo[0] == pytest.approx(0.32741, abs=1e-4) and hi[0] == pytest.approx(0.67259, abs=1e-4)


def test_jeffreys_interval_is_inside_zero_one_for_extreme_counts():
    lo, hi = jeffreys_interval(np.array([0.0, 5.0]), np.array([5.0, 5.0]), 0.90)
    assert lo[0] >= 0 and hi[1] <= 1 and lo[0] < hi[0] and lo[1] < hi[1]
