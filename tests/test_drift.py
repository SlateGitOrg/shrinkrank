import numpy as np
import pytest

from shrinkrank.data import DataError
from shrinkrank.drift import THRESHOLD, drift_for_rule, drift_scan, prob_less


def test_identical_distributions_give_one_half():
    assert prob_less(3, 4, 3, 4) == pytest.approx(0.5, abs=1e-6)


def test_hand_computed_probabilities():
    # X ~ U(0,1), Y ~ Beta(2,1) (density 2y): P(X < Y) = integral of y * 2y = 2/3.
    assert prob_less(1, 1, 2, 1) == pytest.approx(2 / 3, abs=1e-6)
    # Y ~ Beta(1,2) (density 2(1-y)): P(X < Y) = 1/3.
    assert prob_less(1, 1, 1, 2) == pytest.approx(1 / 3, abs=1e-6)


def test_probability_matches_monte_carlo():
    rng = np.random.default_rng(0)
    after, before = rng.beta(30, 70, 400_000), rng.beta(40, 60, 400_000)
    assert prob_less(30, 70, 40, 60) == pytest.approx(float(np.mean(after < before)), abs=0.003)


def test_swapping_arguments_gives_the_complement():
    assert prob_less(5, 9, 8, 4) + prob_less(8, 4, 5, 9) == pytest.approx(1.0, abs=1e-6)


def test_planted_drop_is_flagged_and_the_control_is_not(ds):
    drifted = drift_for_rule(ds, "R40", 14)
    control = drift_for_rule(ds, "R41", 14)
    assert drifted.p_decrease > 0.95 and drifted.flagged
    assert control.p_decrease < 0.95 and not control.flagged
    assert drifted.raw_before == pytest.approx(0.7, abs=0.05)
    assert drifted.raw_after == pytest.approx(0.2, abs=0.05)


def test_counts_before_and_after_partition_the_rule(ds):
    result = drift_for_rule(ds, "R40", 14)
    assert result.n_before + result.n_after == int(ds.cell_counts().n[ds.rules.index("R40")].sum())


def test_threshold_controls_the_flag(ds):
    low = drift_for_rule(ds, "R41", 14, threshold=0.5)
    assert low.flagged == (low.p_decrease > 0.5)
    assert drift_for_rule(ds, "R40", 14, threshold=1.5).flagged is False


def test_scan_orders_by_probability_and_restricts_rules(ds):
    results = drift_scan(ds, 14)
    probs = [r.p_decrease for r in results]
    assert probs == sorted(probs, reverse=True) and results[0].rule_id == "R40"
    assert [r.rule_id for r in drift_scan(ds, 14, ["R41", "R40"])] == ["R40", "R41"]
    assert THRESHOLD == 0.95


def test_an_unchanged_rule_does_not_flag_at_a_different_week(ds):
    assert not drift_for_rule(ds, "R41", 8).flagged


def test_unknown_rule_raises_a_data_error_naming_it(ds):
    with pytest.raises(DataError, match="unknown rule R99"):
        drift_for_rule(ds, "R99", 14)
