"""The keep rule with the shares of a workload: a weighted mean, its uncertainty, and its chance to keep unchanged
code."""

import numpy as np
import pytest

from harness.verdict import Rule, change, early_stop, freedom, judge, scale, speed, spread, t_quantile, variance

RULE = Rule()


def rows(gains: list[float], spreads: list[float], shares: list[float] | None = None, runs: int = 3) -> list[dict]:
    """Kinds whose runs change by gain, gain - spread and gain + spread, with the shares given."""
    made = []
    for index, (gain, width) in enumerate(zip(gains, spreads)):
        ratios = [1 - gain + width * offset for offset in (0, 1, -1, 0.5, -0.5)[:runs]]
        made.append({"kind": str(index + 1), "size": "96x96", "best_s": 1.0, "candidate_s": 1 - gain,
                     "best_runs": [1.0] * runs, "candidate_runs": ratios, "pair_s": 1.0}
                    | ({"share": shares[index]} if shares else {}))
    return made


def test_equal_shares_give_the_verdict_of_kinds_that_count_the_same():
    gains, spreads = [0.01, 0.004, -0.002], [0.002, 0.01, 0.004]
    plain, equal = rows(gains, spreads), rows(gains, spreads, [1 / 3] * 3)
    for key in ("improvement", "uncertainty", "needed", "best_s", "candidate_s", "faster"):
        assert speed(plain, RULE)[key] == pytest.approx(speed(equal, RULE)[key])
    assert judge(plain, 1, 240, RULE) == judge(equal, 1, 240, RULE)
    assert scale(equal, RULE, 1) == 1.0
    assert early_stop(plain[:2], 1, RULE) == early_stop(rows(gains, spreads, [0.25, 0.25, 0.5])[:2], 0.5, RULE)


def test_the_gain_and_its_uncertainty_weigh_each_kind_by_its_share():
    made = rows([0.10, 0.0], [0.01, 0.03], [0.75, 0.25])
    verdict = speed(made, RULE)
    assert verdict["improvement"] == pytest.approx(1 - np.exp(0.75 * change(made[0]) + 0.25 * change(made[1])))
    assert spread(made) == pytest.approx(0.75 ** 2 * variance(made[0]) + 0.25 ** 2 * variance(made[1]))
    assert verdict["uncertainty"] == pytest.approx(1 - np.exp(-np.sqrt(spread(made))))


def test_a_kind_that_is_left_counts_by_its_share_in_the_early_stop():
    # One kind ran with no gain. A rare kind left could not bring the mean up; a common one could.
    assert "out of reach" in early_stop(rows([0.0], [0.001], [0.95]), 0.05, RULE)
    assert early_stop(rows([0.0], [0.001], [0.1]), 0.9, RULE) is None


def test_the_t_quantile_and_the_degrees_of_freedom_of_a_weighted_spread():
    assert t_quantile(0.975, 1) == pytest.approx(12.7062, rel=1e-4)
    assert t_quantile(0.975, 10) == pytest.approx(2.2281, rel=1e-4)
    assert t_quantile(0.99, float("inf")) == pytest.approx(2.3263, rel=1e-4)
    same = rows([0.0] * 4, [0.01] * 4)
    assert freedom(same) == pytest.approx(8)  # four kinds of three runs, alike: 4 x 2
    assert freedom(rows([0.0] * 4, [0.01] * 4, [0.97, 0.01, 0.01, 0.01])) == pytest.approx(2, rel=0.05)
    assert scale(rows([0.0] * 4, [0.01] * 4, [0.97, 0.01, 0.01, 0.01]), RULE, 1) > 2


def test_shares_on_one_kind_keep_unchanged_code_no_more_often_than_equal_shares():
    rng, trials = np.random.default_rng(7), 3000

    def kept(shares: list[float]) -> float:
        count = 0
        for _ in range(trials):
            made = [{"kind": str(index), "best_runs": [1.0] * 3, "candidate_runs": list(np.exp(rng.normal(0, 0.01, 3))),
                     "share": share} for index, share in enumerate(shares)]
            count += judge(made, RULE.looks, 0.0, RULE)["outcome"] == "kept"
        return count / trials

    equal, heavy = kept([1 / 3] * 3), kept([0.8, 0.1, 0.1])
    assert heavy <= equal + 0.005
