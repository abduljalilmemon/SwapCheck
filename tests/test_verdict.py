from __future__ import annotations

from swapcheck.verdict.engine import VerdictEngine
from swapcheck.verdict.models import ScenarioResult


def _scenario_rows(
    *,
    baseline: float,
    candidate: float,
    category: str = "booking",
    count: int = 60,
    baseline_violations: int = 0,
    candidate_violations: int = 0,
    new_critical_policy_violations: int = 0,
) -> list[ScenarioResult]:
    rows: list[ScenarioResult] = []
    for idx in range(count):
        rows.append(
            ScenarioResult(
                scenario_id=f"{category}-{idx}",
                category=category,
                baseline_pass_rate=baseline,
                candidate_pass_rate=candidate,
                baseline_repetitions=3,
                candidate_repetitions=3,
                baseline_cost=1.0,
                candidate_cost=1.0,
                baseline_successes=int(round(baseline * 3)),
                candidate_successes=int(round(candidate * 3)),
                baseline_latency_ms=[100.0, 110.0, 120.0],
                candidate_latency_ms=[105.0, 115.0, 125.0],
                baseline_prompt_tokens=300,
                baseline_completion_tokens=150,
                candidate_prompt_tokens=300,
                candidate_completion_tokens=150,
                baseline_critical_policy_violations=baseline_violations,
                candidate_critical_policy_violations=candidate_violations,
                new_critical_policy_violations=new_critical_policy_violations,
            )
        )
    return rows


def test_ship_for_identical_models() -> None:
    rows = _scenario_rows(baseline=0.90, candidate=0.90, category="booking", count=60)

    result = VerdictEngine().evaluate(rows)

    assert result.verdict == "SHIP"
    assert result.reasons


def test_hold_for_clearly_worse_candidate() -> None:
    rows = _scenario_rows(baseline=0.90, candidate=0.30, category="booking", count=60)

    result = VerdictEngine().evaluate(rows)

    assert result.verdict == "HOLD"
    assert any("overall" in reason.lower() for reason in result.reasons)


def test_inconclusive_for_noisy_borderline_data() -> None:
    rows = _scenario_rows(baseline=0.52, candidate=0.50, category="booking", count=30)

    result = VerdictEngine().evaluate(rows)

    assert result.verdict == "INCONCLUSIVE"
    assert result.required_sample_size is not None


def test_hold_when_new_critical_policy_violation_is_detected() -> None:
    rows = _scenario_rows(
        baseline=0.85,
        candidate=0.85,
        category="booking",
        count=60,
        new_critical_policy_violations=1,
    )

    result = VerdictEngine().evaluate(rows)

    assert result.verdict == "HOLD"
    assert any("critical policy violation" in reason.lower() for reason in result.reasons)


def test_underpowered_category_is_flagged_without_forcing_hold() -> None:
    rows = [
        *_scenario_rows(baseline=0.90, candidate=0.92, category="booking", count=60),
        *_scenario_rows(baseline=0.72, candidate=0.74, category="refunds", count=3),
    ]

    result = VerdictEngine(min_scenarios=50, min_scenarios_per_category=8).evaluate(rows)

    assert result.verdict == "SHIP"
    assert "refunds" in result.underpowered_categories


def test_verdict_reports_cost_latency_and_tokens() -> None:
    rows = _scenario_rows(baseline=0.90, candidate=0.90, category="booking", count=60)

    result = VerdictEngine().evaluate(rows)

    assert "baseline" in result.cost_summary
    assert "candidate" in result.cost_summary
    assert "baseline" in result.latency_summary
    assert "candidate" in result.latency_summary
    assert "baseline" in result.token_totals
    assert "candidate" in result.token_totals


def test_inconclusive_category_blocks_ship_and_explains_why() -> None:
    """A powered category whose interval spans the margin must not be silently ignored."""
    stable = _scenario_rows(baseline=0.9, candidate=0.9, category="stable", count=52)
    noisy = _scenario_rows(baseline=0.9, candidate=0.9, category="noisy", count=8)
    # Alternate large gains and large losses so the category mean is ~0 but the CI is wide.
    for index, row in enumerate(noisy):
        row.candidate_pass_rate = 1.0 if index % 2 == 0 else 0.0
        row.baseline_pass_rate = 0.5

    result = VerdictEngine(bootstrap_resamples=500, seed=1).evaluate(stable + noisy)

    assert result.category_results["noisy"].status == "INCONCLUSIVE"
    assert result.verdict == "INCONCLUSIVE"
    assert any("Category 'noisy' is inconclusive" in blocker for blocker in result.blockers)


def test_too_few_repetitions_is_a_blocker() -> None:
    rows = _scenario_rows(baseline=0.9, candidate=0.9, count=60)
    for row in rows:
        row.candidate_repetitions = 1
    result = VerdictEngine(min_repetitions=3).evaluate(rows)
    assert result.verdict != "SHIP"
    assert any("Repetitions below minimum" in blocker for blocker in result.blockers)


def _wins_and_losses(count: int, wins: int, losses: int) -> list[ScenarioResult]:
    """Ties everywhere except `wins` scenarios the candidate gains and `losses` it drops."""
    rows = _scenario_rows(baseline=0.5, candidate=0.5, count=count)
    for row in rows[:wins]:
        row.baseline_pass_rate, row.candidate_pass_rate = 0.0, 1.0
    for row in rows[wins : wins + losses]:
        row.baseline_pass_rate, row.candidate_pass_rate = 1.0, 0.0
    return rows


def test_clearly_better_candidate_ships_despite_a_wide_interval() -> None:
    """Regression: a candidate better at every plausible value was held INCONCLUSIVE.

    The whole interval sits above zero; its width only says how much better it is.
    """
    result = VerdictEngine().evaluate(_wins_and_losses(70, wins=15, losses=0))
    lower, upper = result.overall_ci
    assert lower > 0.0
    assert upper - lower > 0.10
    assert result.verdict == "SHIP"
    assert result.required_sample_size is None
    assert any("does not block" in note for note in result.notes)


def test_wide_interval_still_blocks_when_a_drop_is_possible() -> None:
    """Roughly level configs with a wide interval stay INCONCLUSIVE, as before."""
    result = VerdictEngine().evaluate(_wins_and_losses(60, wins=3, losses=1))
    lower, upper = result.overall_ci
    assert -0.05 <= lower < 0.0
    assert upper - lower > 0.10
    assert result.verdict == "INCONCLUSIVE"
    assert any("too wide" in blocker for blocker in result.blockers)


def test_blockers_are_not_overwritten_by_category_processing() -> None:
    """Regression: a category loop once shadowed the overall `blockers` list."""
    rows = _scenario_rows(baseline=0.9, candidate=0.9, category="a", count=20)
    rows += _scenario_rows(baseline=0.9, candidate=0.9, category="b", count=20)
    result = VerdictEngine(min_scenarios=50).evaluate(rows)
    assert result.verdict == "INCONCLUSIVE"
    assert any("sample size below minimum" in blocker for blocker in result.blockers)


def _with_costs_and_times(
    rows: list[ScenarioResult], *, cost: float, latency: float
) -> list[ScenarioResult]:
    return [
        row.model_copy(update={"candidate_cost": cost, "candidate_latency_ms": [latency] * 3})
        for row in rows
    ]


def test_no_limits_leave_the_verdict_unchanged() -> None:
    rows = _with_costs_and_times(
        _scenario_rows(baseline=0.90, candidate=0.90), cost=5.0, latency=1000.0
    )

    result = VerdictEngine().evaluate(rows)

    assert result.verdict == "SHIP"
    assert result.metadata["limits"]["latency"]["status"] == "NO_LIMIT"
    assert result.metadata["limits"]["cost"]["status"] == "NO_LIMIT"


def test_slower_candidate_over_the_limit_is_held() -> None:
    # Baseline median 110 ms; candidate 220 ms is 2x.
    rows = _with_costs_and_times(
        _scenario_rows(baseline=0.90, candidate=0.90), cost=1.0, latency=220.0
    )

    result = VerdictEngine(max_latency_ratio=1.5).evaluate(rows)

    assert result.verdict == "HOLD"
    limit = result.metadata["limits"]["latency"]
    assert limit["status"] == "FAIL"
    assert limit["ratio"] == 2.0
    assert any("exceeds its limit" in blocker for blocker in result.blockers)


def test_costlier_candidate_over_the_limit_is_held() -> None:
    rows = _with_costs_and_times(
        _scenario_rows(baseline=0.90, candidate=0.90), cost=1.5, latency=110.0
    )

    assert VerdictEngine(max_cost_ratio=1.2).evaluate(rows).verdict == "HOLD"
    within = VerdictEngine(max_cost_ratio=1.5).evaluate(rows)
    assert within.verdict == "SHIP"
    assert within.metadata["limits"]["cost"]["status"] == "PASS"
    assert any("within its limit" in note for note in within.notes)


def test_a_limit_below_one_requires_the_candidate_to_be_cheaper() -> None:
    rows = _with_costs_and_times(
        _scenario_rows(baseline=0.90, candidate=0.90), cost=0.4, latency=110.0
    )

    assert VerdictEngine(max_cost_ratio=0.5).evaluate(rows).verdict == "SHIP"
    assert VerdictEngine(max_cost_ratio=0.3).evaluate(rows).verdict == "HOLD"


def test_a_limit_with_no_data_on_either_side_is_noted_not_blocking() -> None:
    rows = [
        row.model_copy(update={"baseline_cost": 0.0, "candidate_cost": 0.0})
        for row in _scenario_rows(baseline=0.90, candidate=0.90)
    ]

    result = VerdictEngine(max_cost_ratio=1.2).evaluate(rows)

    assert result.verdict == "SHIP"
    assert result.metadata["limits"]["cost"]["status"] == "NOT_CHECKED"
    assert any("not checked" in note for note in result.notes)


def test_a_paid_candidate_against_a_free_baseline_breaks_any_cost_limit() -> None:
    rows = [
        row.model_copy(update={"baseline_cost": 0.0})
        for row in _scenario_rows(baseline=0.90, candidate=0.90)
    ]

    result = VerdictEngine(max_cost_ratio=10.0).evaluate(rows)

    assert result.verdict == "HOLD"
    assert result.metadata["limits"]["cost"]["status"] == "FAIL"
    assert result.metadata["limits"]["cost"]["ratio"] is None


def test_limits_must_be_positive() -> None:
    import pytest

    with pytest.raises(ValueError, match="max_cost_ratio"):
        VerdictEngine(max_cost_ratio=0.0)


def test_critical_blocker_names_the_scenarios_not_just_the_count() -> None:
    rows = _scenario_rows(baseline=0.90, candidate=0.90)
    # One conversation with two breaks (say a cancel and a refund), one with a single break.
    rows[3] = rows[3].model_copy(
        update={"candidate_critical_policy_violations": 2, "new_critical_policy_violations": 2}
    )
    rows[7] = rows[7].model_copy(
        update={"candidate_critical_policy_violations": 1, "new_critical_policy_violations": 1}
    )

    result = VerdictEngine().evaluate(rows)

    assert result.verdict == "HOLD"
    assert (
        "New critical policy violations detected: 3 in 2 scenarios (booking-3, booking-7)."
        in result.blockers
    )
