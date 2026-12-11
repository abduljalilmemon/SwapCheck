"""Unit tests for the self-contained HTML report."""

from __future__ import annotations

from swapcheck.reports.html import render_html_report
from swapcheck.runs import TrajectoryRecord
from swapcheck.scenarios.trajectory import Trajectory, TurnRecord
from swapcheck.scoring.models import PolicyViolation, ScoreBreakdown
from swapcheck.verdict.models import CategoryResult, VerdictResult

HOSTILE = '<script>alert("x")</script><img src=x onerror=alert(1)>'


def _record(role: str, passed: bool) -> TrajectoryRecord:
    turn = TurnRecord(
        turn_index=0,
        user_turn=f"Cancel BKG-1 {HOSTILE}",
        assistant_text=f"Done {HOSTILE}",
        tool_results=[
            {
                "call_id": "c1",
                "name": "cancel_booking",
                "arguments": {"booking_id": "BKG-1", "reason": HOSTILE},
                "result": {"success": False, "error": HOSTILE},
            }
        ],
    )
    score = ScoreBreakdown(passed=passed)
    if not passed:
        score.policy_violations.append(
            PolicyViolation(rule_id="refund_tier_mismatch", severity="major", detail=HOSTILE)
        )
        score.add_failure(f"DB mismatch {HOSTILE}")
    return TrajectoryRecord(
        trajectory_id=f"BKG-1__{role}__rep0",
        role=role,
        config_name=role,
        scenario_id="BKG-1",
        category="cancellation",
        repetition_index=0,
        trajectory=Trajectory(scenario_id="BKG-1", category="cancellation", turns=[turn]),
        score=score,
        passed=passed,
    )


def _render() -> str:
    verdict = VerdictResult(
        verdict="HOLD",
        reasons=[],
        overall_delta=-1.0,
        overall_ci=(-1.0, -1.0),
        category_results={
            "cancellation": CategoryResult(
                category="cancellation",
                scenario_count=1,
                estimate=-1.0,
                ci=(-1.0, -1.0),
                powered=False,
                status="UNDERPOWERED",
            )
        },
        blockers=[f"Blocker {HOSTILE}"],
    )
    return render_html_report(
        verdict,
        baseline_name=f"base {HOSTILE}",
        candidate_name="cand",
        suite_path="suites/x",
        summary={"pass_rates": {"baseline": 1.0, "candidate": 0.0}},
        records=[_record("baseline", True), _record("candidate", False)],
    )


def test_run_text_is_escaped_so_it_cannot_inject_markup() -> None:
    page = _render()
    assert "<img" not in page
    assert "<script>alert" not in page
    assert page.count("<script>") == 1  # only the page's own filter script
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in page


def test_page_blocks_outside_loads_and_marks_the_worse_scenario() -> None:
    page = _render()
    assert "default-src 'none'" in page
    assert 'data-tags="worse any-fail"' in page
    assert "too few tests for a range" in page
    assert "refund_tier_mismatch" in page
