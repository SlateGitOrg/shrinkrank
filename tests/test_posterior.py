import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from shrinkrank.data import build_dataset
from shrinkrank.posterior import CellPosterior, cell_posteriors, rule_posteriors
from shrinkrank.prior import BetaPrior, PriorSet, fit_priors


def _grid(tp, n, alpha=3.0, beta=2.0, level=0.9):
    tp, n = np.array(tp), np.array(n)
    return CellPosterior(alpha + tp, beta + n - tp, tp, n, level)


def test_posterior_with_no_alerts_equals_the_prior():
    post = _grid([[0]], [[0]], alpha=3.0, beta=2.0)
    assert (post.a[0, 0], post.b[0, 0]) == (3.0, 2.0)
    assert post.mean[0, 0] == 0.6
    assert np.isnan(post.raw[0, 0])


def test_posterior_with_many_alerts_matches_the_raw_proportion():
    post = _grid([[7300]], [[10000]])
    assert abs(post.mean[0, 0] - 0.73) < 0.01
    assert post.hi[0, 0] - post.lo[0, 0] < 0.02


def test_hand_computed_posterior_mean():
    # Beta(3, 2) prior, 2 of 2 true positives -> Beta(5, 2), mean 5/7.
    assert abs(_grid([[2]], [[2]]).mean[0, 0] - 5 / 7) < 1e-12


def test_small_cells_move_further_toward_the_prior_than_large_ones():
    prior_mean = 3 / 5
    small = _grid([[2]], [[2]]).mean[0, 0]
    large = _grid([[200]], [[200]]).mean[0, 0]
    assert prior_mean < small < large < 1.0


def test_interval_brackets_the_mean_and_widens_with_level():
    narrow = _grid([[6]], [[10]], level=0.5)
    wide = _grid([[6]], [[10]], level=0.95)
    assert wide.lo[0, 0] < narrow.lo[0, 0] < narrow.mean[0, 0] < narrow.hi[0, 0] < wide.hi[0, 0]


@given(st.integers(0, 200), st.integers(0, 200))
def test_posterior_mean_lies_between_prior_mean_and_raw_proportion(extra, tp_seed):
    n = extra + 1
    tp = tp_seed % (n + 1)
    mean = _grid([[tp]], [[n]]).mean[0, 0]
    low, high = sorted([0.6, tp / n])
    assert low - 1e-12 <= mean <= high + 1e-12


def test_cell_posteriors_use_each_rules_own_prior():
    ds = build_dataset(
        ["A1", "A2", "A3"], ["R1", "R1", "R2"], ["T1", "T1", "T1"],
        [1767571200, 1767571201, 1767571202], ["tp", "fp", "tp"], [1, 1, 1],
    )  # fmt: skip
    priors = PriorSet(("R1", "R2"), (BetaPrior(1, 1), BetaPrior(10, 10)), BetaPrior(1, 1))
    post = cell_posteriors(ds, priors)
    assert post.a[:, 0].tolist() == [2.0, 11.0]
    assert post.b[:, 0].tolist() == [2.0, 10.0]


def test_pooled_rule_mean_is_the_alert_weighted_cell_mean():
    post = _grid([[2, 40]], [[2, 50]])
    pooled = rule_posteriors(post)[0]
    expected = (2 * post.mean[0, 0] + 50 * post.mean[0, 1]) / 52
    assert abs(pooled.mean - expected) < 1e-12
    assert pooled.lo < pooled.mean < pooled.hi


def test_pooled_rule_interval_is_deterministic_and_skips_empty_rules():
    post = _grid([[2, 40], [0, 0]], [[2, 50], [0, 0]])
    first, second = rule_posteriors(post), rule_posteriors(post)
    assert first[0] == second[0]
    assert first[1] is None


def test_pooled_interval_tightens_with_more_alerts():
    few = rule_posteriors(_grid([[3, 3]], [[5, 5]]))[0]
    many = rule_posteriors(_grid([[300, 300]], [[500, 500]]))[0]
    assert (many.hi - many.lo) < (few.hi - few.lo) / 5


def test_empty_cell_posterior_equals_its_rules_fitted_prior():
    rule, tenant, disp = [], [], []
    for t, tp in (("T1", 6), ("T2", 8), ("T3", 5)):
        for i in range(10):
            rule.append("R1")
            tenant.append(t)
            disp.append("tp" if i < tp else "fp")
    rule.append("R2")
    tenant.append("T1")
    disp.append("tp")
    count = len(rule)
    ds = build_dataset(
        [f"A{i}" for i in range(count)], rule, tenant,
        [1767571200 + 60 * i for i in range(count)], disp, [1.0] * count,
    )  # fmt: skip
    priors = fit_priors(ds)
    post = cell_posteriors(ds, priors)
    r, t = ds.rules.index("R2"), ds.tenants.index("T3")
    assert post.n[r, t] == 0
    prior = priors.priors[r]
    assert (post.a[r, t], post.b[r, t]) == (prior.alpha, prior.beta)
    assert np.isnan(post.raw[r, t])
