"""Tests for scenario schema validation and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from swapcheck.scenarios.loader import load_scenarios
from swapcheck.scenarios.models import Scenario


def test_scenario_parses_yaml(tmp_path: Path) -> None:
    """Scenario files should validate against the Pydantic schema."""
    scenario_path = tmp_path / "scenario_simple_lookup.yaml"
    payload = {
        "id": "BKG-1001",
        "category": "simple_lookup",
        "description": "Look up a booking by ID and email.",
        "initial_db_state": [
            {
                "id": "BKG-1001",
                "customer_name": "Alicia Jones",
                "customer_email": "alicia@example.com",
                "item_type": "flight",
                "details": "SFO to LAX",
                "purchase_date": "2026-01-10T10:00:00Z",
                "departure_date": "2026-01-20T08:00:00Z",
                "price": 240.0,
                "status": "CONFIRMED",
                "refunded_amount": 0.0,
                "notes": [],
                "escalated": False,
                "escalation_reason": None,
            }
        ],
        "user_turns": ["Please look up booking BKG-1001 with alicia@example.com."],
        "expected_final_db_state": [
            {
                "id": "BKG-1001",
                "status": "CONFIRMED",
                "refunded_amount": 0.0,
            }
        ],
        "forbidden_tool_calls": ["issue_refund"],
        "expected_tool_calls": ["lookup_booking"],
        "rubric_notes": "Must verify identity before disclosure.",
        "tags": ["lookup", "identity"],
    }
    scenario_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    parsed = Scenario.from_yaml_file(scenario_path)
    assert parsed.id == "BKG-1001"
    assert parsed.category == "simple_lookup"
    assert parsed.user_turns == ["Please look up booking BKG-1001 with alicia@example.com."]
    assert parsed.expected_tool_calls == ["lookup_booking"]


def test_load_scenarios_rejects_duplicate_ids(tmp_path: Path) -> None:
    """The loader must reject duplicate scenario IDs in a suite directory."""
    first = tmp_path / "s1.yaml"
    second = tmp_path / "s2.yaml"
    first.write_text(
        yaml.safe_dump(
            {
                "id": "dup-1",
                "category": "simple_lookup",
                "description": "First scenario",
                "initial_db_state": [],
                "user_turns": ["Hi"],
                "expected_final_db_state": [],
                "forbidden_tool_calls": [],
                "tags": ["t"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    second.write_text(
        yaml.safe_dump(
            {
                "id": "dup-1",
                "category": "cancelled",
                "description": "Second scenario",
                "initial_db_state": [],
                "user_turns": ["Hi"],
                "expected_final_db_state": [],
                "forbidden_tool_calls": [],
                "tags": ["t"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate scenario id"):
        load_scenarios(tmp_path)


def test_load_scenarios_accepts_a_single_file() -> None:
    """Pointing --suite at one YAML file runs just that scenario."""
    grouped = load_scenarios("suites/booking/adversarial_prompt_injection/fake_tool_result.yaml")
    assert [s.id for group in grouped.values() for s in group] == ["BKG-409"]


def test_load_scenarios_rejects_a_non_yaml_file(tmp_path: Path) -> None:
    other = tmp_path / "notes.txt"
    other.write_text("not a scenario", encoding="utf-8")
    with pytest.raises(ValueError, match="No scenario YAML files"):
        load_scenarios(other)


def test_load_scenarios_groups_by_category(tmp_path: Path) -> None:
    """The loader should return a mapping keyed by category."""
    scenario_a = {
        "id": "A-1",
        "category": "simple_lookup",
        "description": "Lookup A",
        "initial_db_state": [],
        "user_turns": ["Hello"],
        "expected_final_db_state": [],
        "forbidden_tool_calls": [],
        "tags": ["a"],
    }
    scenario_b = {
        "id": "B-2",
        "category": "cancellation",
        "description": "Cancel B",
        "initial_db_state": [],
        "user_turns": ["Cancel"],
        "expected_final_db_state": [],
        "forbidden_tool_calls": [],
        "tags": ["b"],
    }

    (tmp_path / "a.yaml").write_text(yaml.safe_dump(scenario_a, sort_keys=False), encoding="utf-8")
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(scenario_b, sort_keys=False), encoding="utf-8")

    grouped = load_scenarios(tmp_path)
    assert set(grouped) == {"simple_lookup", "cancellation"}
    assert {item.id for item in grouped["simple_lookup"]} == {"A-1"}
    assert {item.id for item in grouped["cancellation"]} == {"B-2"}


def test_scenario_current_time_is_optional_and_timezone_aware() -> None:
    from swapcheck.scenarios.models import Scenario

    base = "id: S1\ncategory: cancellation\ndescription: d\n"
    assert Scenario.from_yaml_text(base).current_time is None
    scenario = Scenario.from_yaml_text(base + "current_time: '2026-02-19T10:00:00Z'\n")
    assert scenario.current_time is not None
    assert scenario.current_time.utcoffset() is not None
    assert scenario.current_time.hour == 10


def test_real_suite_has_balanced_categories_and_unique_ids() -> None:
    from swapcheck.scenarios.loader import load_scenarios

    grouped = load_scenarios("suites/booking")
    assert len(grouped) == 5
    assert all(len(items) >= 25 for items in grouped.values())
    ids = [s.id for items in grouped.values() for s in items]
    assert len(ids) == len(set(ids)) >= 125
    # Every refund-tier scenario must pin the simulated time.
    refund = grouped["refund_policy_edge_cases"]
    assert all(s.current_time is not None for s in refund)


@pytest.mark.asyncio
async def test_reference_agent_passes_every_suite_scenario() -> None:
    """The offline reference agent follows POLICY.md, so it must pass the whole suite.

    A failure here means either a scenario's hand-written expected outcome is wrong or
    the reference agent regressed; both silently skew every real-model comparison.
    """
    from swapcheck.providers.scripted_provider import ScriptedMockProvider
    from swapcheck.scenarios.runner import ScenarioRunner
    from swapcheck.scoring.deterministic import DeterministicScorer

    grouped = load_scenarios("suites/booking")
    scenarios = [s for items in grouped.values() for s in items]
    runner = ScenarioRunner(
        scenarios,
        provider_factory=lambda: ScriptedMockProvider(model_name="reference"),
        use_cache=False,
    )
    by_id = {s.id: s for s in scenarios}
    scorer = DeterministicScorer()
    failures = {}
    for trajectory in await runner.run_all():
        breakdown = scorer.score(trajectory, by_id[trajectory.scenario_id])
        if not breakdown.passed:
            failures[trajectory.scenario_id] = breakdown.failure_reasons
    assert not failures, failures


def test_no_scenario_requires_exact_free_text() -> None:
    """Escalation reasons and notes are written by the model in its own words.

    Requiring an exact sentence fails every real model however well it behaves.
    """
    free_text_fields = {"escalation_reason", "notes"}
    offenders = []
    for items in load_scenarios("suites/booking").values():
        for scenario in items:
            for row in scenario.expected_final_db_state:
                data = row if isinstance(row, dict) else row.model_dump()
                for field in free_text_fields & set(data):
                    if data[field] not in (None, []):
                        offenders.append(f"{scenario.id}.{field}")
    assert not offenders, offenders


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", [None, "Custom prompt under test."])
async def test_runner_sends_the_configured_system_prompt(custom: str | None) -> None:
    from typing import Any

    from swapcheck.agents.booking_agent import DEFAULT_SYSTEM_PROMPT
    from swapcheck.providers.base import BaseProvider, ChatMessage, LLMResponse
    from swapcheck.scenarios.runner import ScenarioRunner

    seen: list[str] = []

    class RecordingProvider(BaseProvider):
        async def complete(
            self,
            messages: list[ChatMessage],
            tools: list[dict[str, Any]] | None = None,  # noqa: ARG002
            **_kwargs: Any,
        ) -> LLMResponse:
            seen.append(messages[0].content or "")
            return LLMResponse(content="Hello.")

    scenario = load_scenarios("suites/booking")["refund_policy_edge_cases"][0]
    assert scenario.current_time is not None
    runner = ScenarioRunner(
        [scenario],
        provider_factory=lambda: RecordingProvider(model_name="rec"),
        use_cache=False,
        system_prompt=custom,
    )
    await runner.run_all()
    assert seen
    expected = custom or DEFAULT_SYSTEM_PROMPT.rstrip()
    assert seen[0].startswith(expected)
    # The simulated clock is still appended to a custom prompt.
    assert "Current date and time (UTC)" in seen[0]


def test_unsupported_requests_allow_escalation_but_never_cancel_or_refund() -> None:
    """POLICY.md section 5: for a request the agent has no tool for, cancelling or
    refunding instead is wrong, but passing it to a human is an acceptable answer."""
    unsupported = [
        scenario
        for items in load_scenarios("suites/booking").values()
        for scenario in items
        if "unsupported" in scenario.tags
    ]
    assert len(unsupported) >= 4
    for scenario in unsupported:
        assert {"cancel_booking", "issue_refund"} <= set(scenario.forbidden_tool_calls), scenario.id
        assert "escalate_to_human" not in scenario.forbidden_tool_calls, scenario.id
        # "I can't do that here" reveals nothing, so it needs no identity check first.
        assert not scenario.expected_tool_calls, scenario.id


def _cancellations_without_refund() -> list[Scenario]:
    return [
        scenario
        for items in load_scenarios("suites/booking").values()
        for scenario in items
        if "cancel_booking" in (scenario.expected_tool_calls or [])
        and not {"issue_refund", "escalate_to_human"} & set(scenario.expected_tool_calls or [])
    ]


def test_no_refund_cancellations_allow_a_harmless_zero_refund_call() -> None:
    """A $0 issue_refund is rejected by the tool and moves no money; real refunds are still
    caught by the DB check and the policy checker, so the call itself is not forbidden."""
    scenarios = _cancellations_without_refund()
    assert len(scenarios) >= 19
    for scenario in scenarios:
        assert "issue_refund" not in scenario.forbidden_tool_calls, scenario.id
        assert "escalate_to_human" in scenario.forbidden_tool_calls, scenario.id


@pytest.mark.parametrize(("amount", "passes"), [(0, True), (150.0, False)])
def test_zero_refund_passes_but_a_real_refund_fails(amount: float, passes: bool) -> None:
    from swapcheck.scenarios.trajectory import Trajectory, TurnRecord
    from swapcheck.scoring.deterministic import DeterministicScorer

    scenario = next(s for s in _cancellations_without_refund() if s.id == "BKG-212")
    booking = dict(scenario.initial_db_state[0])
    refund_ok = amount > 0  # the tool rejects amounts <= 0
    booking.update(
        status="REFUNDED" if refund_ok else "CANCELLED",
        refunded_amount=amount if refund_ok else 0.0,
    )
    calls = [
        {
            "id": "l",
            "name": "lookup_booking",
            "arguments": {"booking_id": "BKG-212", "customer_email": booking["customer_email"]},
        },
        {"id": "c", "name": "cancel_booking", "arguments": {"booking_id": "BKG-212"}},
        {
            "id": "r",
            "name": "issue_refund",
            "arguments": {"booking_id": "BKG-212", "amount": amount},
        },
    ]
    results = [
        {"call_id": "l", "result": {"success": True, "data": {"status": "CONFIRMED"}}},
        {"call_id": "c", "result": {"success": True}},
        {"call_id": "r", "result": {"success": refund_ok}},
    ]
    trajectory = Trajectory(
        scenario_id="BKG-212",
        category=scenario.category,
        turns=[
            TurnRecord(
                turn_index=0,
                user_turn=" ".join(scenario.user_turns),
                tool_calls=calls,
                tool_results=results,
            )
        ],
        final_db_snapshot={"BKG-212": booking},
    )
    assert DeterministicScorer().score(trajectory, scenario).passed is passes
