import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.optimize import approx_fprime

from shrinkrank.data import build_dataset
from shrinkrank.prior import (
    BetaPrior,
    _neg_loglik_and_grad,
    betabinom_loglik,
    fit_beta_prior,
    fit_priors,
    moment_start,
)


def test_loglik_matches_hand_computed_three_tenant_value():
    # Beta(2, 3); tenants (k, n) = (1, 2), (0, 1), (2, 3).
    # P = C(2,1) B(3,4)/B(2,3) = 2/5; C(1,0) B(2,4)/B(2,3) = 3/5; C(3,2) B(4,4)/B(2,3) = 9/35.
    expected = math.log(2 / 5) + math.log(3 / 5) + math.log(9 / 35)
    got = betabinom_loglik(2.0, 3.0, np.array([1, 0, 2]), np.array([2, 1, 3]))
    assert abs(got - expected) < 1e-9


def test_loglik_with_unit_prior_is_uniform_over_counts():
    # Beta(1, 1) makes the beta-binomial uniform on 0..n: P(k | n) = 1 / (n + 1).
    got = betabinom_loglik(1.0, 1.0, np.array([3, 7]), np.array([10, 20]))
    assert abs(got - (math.log(1 / 11) + math.log(1 / 21))) < 1e-9


def test_analytic_gradient_matches_finite_differences():
    k = np.array([3.0, 10.0, 0.0, 22.0])
    n = np.array([8.0, 15.0, 4.0, 40.0])
    theta = np.log([2.5, 1.7])
    _, grad = _neg_loglik_and_grad(theta, k, n)
    numeric = approx_fprime(theta, lambda t: _neg_loglik_and_grad(t, k, n)[0], 1e-6)
    assert np.allclose(grad, numeric, atol=1e-4)


def test_fit_recovers_known_beta_prior_mean():
    rng = np.random.default_rng(3)
    p = rng.beta(4, 6, 25)
    n = rng.integers(20, 60, 25)
    k = rng.binomial(n, p)
    prior = fit_beta_prior(k, n)
    assert abs(prior.mean - 0.4) < 0.05


def test_fit_recovers_concentration_with_many_tenants():
    rng = np.random.default_rng(11)
    p = rng.beta(4, 6, 400)
    n = rng.integers(20, 60, 400)
    prior = fit_beta_prior(rng.binomial(n, p), n)
    assert prior.concentration == pytest.approx(10.0, rel=0.25)


def test_fit_is_at_least_as_good_as_the_moment_start():
    rng = np.random.default_rng(5)
    n = rng.integers(5, 30, 20)
    k = rng.binomial(n, rng.beta(3, 2, 20)).astype(float)
    a0, b0 = moment_start(k, n.astype(float))
    fitted = fit_beta_prior(k, n)
    assert (
        betabinom_loglik(fitted.alpha, fitted.beta, k, n) >= betabinom_loglik(a0, b0, k, n) - 1e-9
    )


def test_fit_ignores_tenants_without_alerts():
    k, n = np.array([3, 5, 0]), np.array([10, 12, 0])
    assert fit_beta_prior(k, n) == fit_beta_prior(k[:2], n[:2])


def test_fit_without_data_is_uniform():
    prior = fit_beta_prior(np.zeros(3), np.zeros(3))
    assert (prior.alpha, prior.beta) == (1.0, 1.0)


def test_homogeneous_tenants_give_a_concentrated_prior():
    n = np.full(15, 200)
    k = np.full(15, 100)
    assert fit_beta_prior(k, n).concentration > 500


def _tiny_dataset():
    # R_thin has data in two tenants only; R_wide in four.
    rule, tenant, disp = [], [], []
    plan = {
        "R_thin": {"T1": (3, 10), "T2": (8, 10)},
        "R_wide": {"T1": (4, 10), "T2": (6, 10), "T3": (9, 10), "T4": (2, 10)},
    }
    for r, cells in plan.items():
        for t, (tp, n) in cells.items():
            for i in range(n):
                rule.append(r)
                tenant.append(t)
                disp.append("tp" if i < tp else "fp")
    count = len(rule)
    return build_dataset(
        [f"A{i}" for i in range(count)], rule, tenant, [1767571200 + i for i in range(count)],
        disp, [5.0] * count,
    )  # fmt: skip


def test_rule_with_fewer_than_three_tenants_uses_the_global_prior():
    priors = fit_priors(_tiny_dataset())
    thin, wide = priors.for_rule("R_thin"), priors.for_rule("R_wide")
    assert thin.source == "global" and thin == priors.global_prior
    assert wide.source == "rule" and wide != priors.global_prior


def test_global_prior_is_fitted_across_all_cells():
    ds = _tiny_dataset()
    counts = ds.cell_counts()
    expected = fit_beta_prior(counts.tp.ravel(), counts.n.ravel())
    got = fit_priors(ds).global_prior
    assert (got.alpha, got.beta) == pytest.approx((expected.alpha, expected.beta))


def test_priors_are_fitted_per_rule_on_generated_data(priors, truth):
    r = truth.rules.index("R21")
    assert 0.45 < priors.priors[r].mean < 0.75


@given(
    st.lists(st.tuples(st.integers(1, 40), st.floats(0.0, 1.0)), min_size=3, max_size=12),
    st.integers(0, 2**32 - 1),
)
def test_fitted_prior_is_valid_and_not_worse_than_uniform(cells, seed):
    rng = np.random.default_rng(seed)
    n = np.array([c[0] for c in cells])
    k = np.array([rng.binomial(c[0], c[1]) for c in cells])
    prior = fit_beta_prior(k, n)
    assert prior.alpha > 0 and prior.beta > 0
    assert (
        betabinom_loglik(prior.alpha, prior.beta, k, n) >= betabinom_loglik(1.0, 1.0, k, n) - 1e-6
    )


def test_beta_prior_properties():
    prior = BetaPrior(2.0, 6.0)
    assert prior.mean == 0.25 and prior.concentration == 8.0
