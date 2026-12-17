"""Typer command-line interface for SwapCheck."""

from __future__ import annotations

import asyncio
import csv
import json
import random
import re
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from litellm.exceptions import RateLimitError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from swapcheck.cache import ResponseCache
from swapcheck.config import ModelConfig, load_model_config
from swapcheck.providers import build_provider
from swapcheck.reports.html import render_html_report
from swapcheck.reports.json_export import export_json_report
from swapcheck.reports.markdown import render_markdown_report
from swapcheck.runs import (
    ROLES,
    TrajectoryRecord,
    build_scenario_results,
    build_summary,
    decide_pass,
    judge_metrics,
    load_manifest,
    load_records,
    make_trajectory_id,
    rescore_records,
    stale_scenarios,
    verdict_from_dict,
    verdict_to_dict,
    write_run,
)
from swapcheck.scenarios.loader import load_scenarios
from swapcheck.scenarios.models import Scenario
from swapcheck.scenarios.runner import CachedProvider, ScenarioRunner
from swapcheck.scenarios.trajectory import Trajectory
from swapcheck.scoring.calibration import LABEL_TEMPLATE, summarize_calibration
from swapcheck.scoring.deterministic import DeterministicScorer
from swapcheck.scoring.judge import JudgeScorer
from swapcheck.verdict.engine import VerdictEngine

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    # Local variables can hold API keys; keep them out of crash output.
    pretty_exceptions_show_locals=False,
    help="Statistically grounded evaluation harness for tool-using LLM agents.",
)
console = Console()

DEFAULT_CACHE_PATH = Path(".swapcheck_cache.db")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    repo_candidate = _project_root() / candidate
    if repo_candidate.exists():
        return repo_candidate
    return candidate


_SECRET_LIKE = re.compile(
    r"(key=)[^&\s\"']+|\b(sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{20,})", re.IGNORECASE
)


def _provider_reason(exc: Exception, limit: int = 300) -> str:
    """A short, key-redacted excerpt of a provider error (e.g. which quota was hit)."""
    text = " ".join(str(exc).split())
    text = _SECRET_LIKE.sub(lambda m: (m.group(1) or "") + "***", text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _fail(message: str, code: int = 1) -> typer.Exit:
    console.print(f"[red]{message}[/red]", markup=True)
    return typer.Exit(code=code)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


async def _run_config(
    *,
    config: ModelConfig,
    scenarios: list[Scenario],
    runs: int,
    concurrency: int,
    max_cost: float | None,
    cache: ResponseCache | None,
) -> list[Trajectory]:
    runner = ScenarioRunner(
        scenarios=scenarios,
        repetitions=runs,
        max_concurrency=concurrency,
        provider_factory=lambda: build_provider(config),
        cache=cache,
        max_cost=max_cost,
        use_cache=cache is not None,
        system_prompt=config.system_prompt,
    )
    return await runner.run_all()


async def _judge_records(
    records: list[TrajectoryRecord],
    *,
    scorer: JudgeScorer,
    concurrency: int,
    max_cost: float | None,
) -> int:
    """Attach judge results to records. Returns how many were skipped because of the budget."""
    semaphore = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()
    spent = 0.0
    skipped = 0

    async def judge_one(record: TrajectoryRecord) -> None:
        nonlocal spent, skipped
        async with semaphore:
            async with lock:
                if max_cost is not None and spent >= max_cost:
                    skipped += 1
                    return
            result = await scorer.score(record.trajectory, scenario_id=record.scenario_id)
            async with lock:
                spent += float(result.cost)
        record.judge_result = result.model_dump()

    await asyncio.gather(*(judge_one(record) for record in records))
    return skipped


def _refuse_same_model(judge: ModelConfig, others: dict[str, ModelConfig]) -> None:
    for role, config in others.items():
        if judge.model == config.model:
            raise _fail(
                f"The judge model '{judge.model}' is the same as the {role} model. "
                "Use a different model for the judge to avoid self-preference bias.",
                code=2,
            )


MaxLatencyRatio = Annotated[
    float | None,
    typer.Option(
        "--max-latency-ratio",
        help=(
            "HOLD if the candidate's median time per conversation is more than this many "
            "times the baseline's (for example 1.5). Default: no limit."
        ),
    ),
]
MaxCostRatio = Annotated[
    float | None,
    typer.Option(
        "--max-cost-ratio",
        help=(
            "HOLD if the candidate's total cost is more than this many times the "
            "baseline's (for example 1.2). Default: no limit."
        ),
    ),
]


def _check_ratio_limits(*limits: float | None) -> None:
    if any(limit is not None and limit <= 0 for limit in limits):
        raise _fail("--max-latency-ratio and --max-cost-ratio must be greater than 0.", code=2)


@app.command()
def run(
    baseline: Annotated[Path, typer.Option("--baseline", help="Baseline model config (YAML).")],
    candidate: Annotated[Path, typer.Option("--candidate", help="Candidate model config (YAML).")],
    suite: Annotated[
        Path, typer.Option("--suite", help="Scenario suite directory, or one scenario file.")
    ],
    judge: Annotated[
        Path | None, typer.Option("--judge", help="Judge model config (YAML). Optional.")
    ] = None,
    runs: Annotated[
        int | None,
        typer.Option(
            "--runs",
            min=1,
            help=(
                "Repetitions per scenario. Default: 3, or 1 when both models run at "
                "temperature 0 (their answers repeat, so extra runs add no information)."
            ),
        ),
    ] = None,
    margin: Annotated[
        float, typer.Option("--margin", min=0.0, max=1.0, help="Overall non-inferiority margin.")
    ] = 0.05,
    category_margin: Annotated[float, typer.Option("--category-margin", min=0.0, max=1.0)] = 0.10,
    min_scenarios: Annotated[int, typer.Option("--min-scenarios", min=1)] = 50,
    min_scenarios_per_category: Annotated[
        int, typer.Option("--min-scenarios-per-category", min=1)
    ] = 8,
    min_repetitions: Annotated[
        int | None,
        typer.Option(
            "--min-repetitions",
            min=1,
            help="Repetitions needed for SHIP. Default: 3, or 1 when both models run at temperature 0.",
        ),
    ] = None,
    bootstrap_resamples: Annotated[int, typer.Option("--bootstrap-resamples", min=100)] = 2000,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    max_cost: Annotated[
        float | None,
        typer.Option(
            "--max-cost",
            min=0.0,
            help="USD budget, applied separately to the baseline run, the candidate run and the judge.",
        ),
    ] = None,
    max_latency_ratio: MaxLatencyRatio = None,
    max_cost_ratio: MaxCostRatio = None,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 4,
    judge_affects_pass: Annotated[
        bool,
        typer.Option(
            "--judge-affects-pass",
            help="Require the judge to pass a trajectory too. Off by default.",
        ),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Run directory (default: runs/<timestamp>)."),
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", help="Markdown report path (default: in run dir).")
    ] = None,
    json_output: Annotated[
        Path | None, typer.Option("--json-output", help="JSON report path (default: in run dir).")
    ] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Disable response caching.")] = False,
    cache_path: Annotated[Path, typer.Option("--cache-path")] = DEFAULT_CACHE_PATH,
    fail_on: Annotated[
        str,
        typer.Option(
            "--fail-on",
            help=(
                "Exit non-zero for CI gating: 'hold' fails on HOLD (exit 10); 'not-ship' also "
                "fails on INCONCLUSIVE (exit 11). Default: never."
            ),
        ),
    ] = "never",
) -> None:
    """Run a baseline-vs-candidate evaluation over a scenario suite."""
    if fail_on not in {"never", "hold", "not-ship"}:
        raise _fail("--fail-on must be one of: never, hold, not-ship.", code=2)
    if judge_affects_pass and judge is None:
        raise _fail("--judge-affects-pass requires --judge.", code=2)
    _check_ratio_limits(max_latency_ratio, max_cost_ratio)

    try:
        baseline_config = load_model_config(_resolve_path(baseline))
        candidate_config = load_model_config(_resolve_path(candidate))
        judge_config = load_model_config(_resolve_path(judge)) if judge is not None else None
    except FileNotFoundError as exc:
        raise _fail(
            f"{exc}. Copy the matching configs/*.example.yaml to a new file and edit it.", code=2
        ) from exc
    except ValueError as exc:
        raise _fail(f"Invalid model config: {exc}", code=2) from exc
    if judge_config is not None:
        _refuse_same_model(
            judge_config, {"baseline": baseline_config, "candidate": candidate_config}
        )
    # Build each provider once up front so a missing API key or unknown backend fails
    # cleanly here instead of as a traceback in the middle of the run.
    for config in (baseline_config, candidate_config, judge_config):
        if config is None:
            continue
        try:
            build_provider(config)
        except ValueError as exc:
            raise _fail(f"Config '{config.name}': {exc}", code=2) from exc

    deterministic = baseline_config.temperature == 0 and candidate_config.temperature == 0
    default_repetitions = 1 if deterministic else 3
    if runs is None:
        runs = default_repetitions
        if deterministic:
            console.print(
                "Both models run at temperature 0, so each scenario runs once (their answers "
                "repeat). Pass --runs 3 to measure run-to-run variation anyway."
            )
    if min_repetitions is None:
        min_repetitions = default_repetitions

    suite_path = _resolve_path(suite)
    grouped = load_scenarios(suite_path)
    scenarios = [scenario for category in sorted(grouped) for scenario in grouped[category]]
    scenario_by_id = {scenario.id: scenario for scenario in scenarios}

    run_dir = output_dir or Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = None if no_cache else ResponseCache(db_path=cache_path)

    configs = {"baseline": baseline_config, "candidate": candidate_config}
    scorer = DeterministicScorer()
    records: list[TrajectoryRecord] = []
    for role in ROLES:
        config = configs[role]
        prompt_note = (
            f", prompt from {config.system_prompt_file}"
            if config.system_prompt_file
            else ", custom prompt"
            if config.system_prompt
            else ""
        )
        console.print(
            f"Running {role} '{config.name}': {len(scenarios)} scenarios x {runs} runs{prompt_note}"
        )
        try:
            trajectories = asyncio.run(
                _run_config(
                    config=config,
                    scenarios=scenarios,
                    runs=runs,
                    concurrency=concurrency,
                    max_cost=max_cost,
                    cache=cache,
                )
            )
        except RateLimitError as exc:
            resume = (
                "Every response received so far is cached: run the same command again "
                "later and it resumes where it stopped."
                if cache is not None
                else "Caching is off (--no-cache), so a rerun starts from scratch."
            )
            raise _fail(
                f"The {role} model '{config.model}' is still rate limited after waiting and "
                f"retrying. If this is a daily quota, wait until it resets; if it is a "
                f"per-minute quota, set a lower requests_per_minute in the config. {resume}"
                f"\nProvider said: {_provider_reason(exc)}",
                code=4,
            ) from exc
        for trajectory in trajectories:
            scenario = scenario_by_id[trajectory.scenario_id]
            breakdown = scorer.score(trajectory, scenario)
            records.append(
                TrajectoryRecord(
                    trajectory_id=make_trajectory_id(
                        trajectory.scenario_id, role, trajectory.repetition_index
                    ),
                    role=role,
                    config_name=config.name,
                    scenario_id=trajectory.scenario_id,
                    category=trajectory.category,
                    repetition_index=trajectory.repetition_index,
                    trajectory=trajectory,
                    score=breakdown,
                    passed=breakdown.passed,
                )
            )

    judge_skipped = 0
    if judge_config is not None:
        console.print(f"Judging {len(records)} trajectories with '{judge_config.name}'")
        judge_provider = build_provider(judge_config)
        if cache is not None:
            judge_provider = CachedProvider(provider=judge_provider, cache=cache)
        judge_scorer = JudgeScorer(provider=judge_provider)
        to_judge = [record for record in records if not record.trajectory.budget_exceeded]
        judge_skipped = asyncio.run(
            _judge_records(
                to_judge, scorer=judge_scorer, concurrency=concurrency, max_cost=max_cost
            )
        )
        if judge_skipped and judge_affects_pass:
            raise _fail(
                f"The judge budget ran out with {judge_skipped} trajectories unjudged, and "
                "--judge-affects-pass is set. Raise --max-cost or drop --judge-affects-pass.",
                code=3,
            )

    for record in records:
        record.passed = decide_pass(
            record.score, record.judge_result, judge_affects_pass=judge_affects_pass
        )

    results = build_scenario_results(records)
    if not results:
        raise _fail("No scenario completed under both configs; nothing to evaluate.", code=3)

    verdict = VerdictEngine(
        epsilon_overall=margin,
        epsilon_category=category_margin,
        min_scenarios=min_scenarios,
        min_scenarios_per_category=min_scenarios_per_category,
        min_repetitions=min_repetitions,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        max_latency_ratio=max_latency_ratio,
        max_cost_ratio=max_cost_ratio,
    ).evaluate(results)

    metrics = judge_metrics(records)
    if metrics is not None:
        verdict.metadata["judge_metrics"] = metrics
    summary = build_summary(records, results)

    settings = {
        "runs": runs,
        "margin": margin,
        "category_margin": category_margin,
        "min_scenarios": min_scenarios,
        "min_scenarios_per_category": min_scenarios_per_category,
        "min_repetitions": min_repetitions,
        "bootstrap_resamples": bootstrap_resamples,
        "seed": seed,
        "max_cost": max_cost,
        "max_latency_ratio": max_latency_ratio,
        "max_cost_ratio": max_cost_ratio,
        "concurrency": concurrency,
        "judge_affects_pass": judge_affects_pass,
        "cache": not no_cache,
        "judge_skipped_for_budget": judge_skipped,
    }
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "suite": str(suite_path),
        "baseline": baseline_config.model_dump(),
        "candidate": candidate_config.model_dump(),
        "judge": judge_config.model_dump() if judge_config is not None else None,
        "settings": settings,
        "verdict": verdict_to_dict(verdict),
        "summary": summary,
    }
    write_run(run_dir, records, manifest)

    # Forward slashes, so reports read the same whichever OS made them.
    suite_shown = str(suite).replace("\\", "/")
    report_text = render_markdown_report(
        verdict,
        baseline_name=baseline_config.name,
        candidate_name=candidate_config.name,
        suite_path=suite_shown,
        summary=summary,
    )
    markdown_path = output or run_dir / "report.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(report_text, encoding="utf-8")
    json_path = json_output or run_dir / "report.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        export_json_report(
            verdict,
            baseline_name=baseline_config.name,
            candidate_name=candidate_config.name,
            suite_path=suite_shown,
            summary=summary,
        ),
        encoding="utf-8",
    )

    (run_dir / "report.html").write_text(
        render_html_report(
            verdict,
            baseline_name=baseline_config.name,
            candidate_name=candidate_config.name,
            suite_path=suite_shown,
            summary=summary,
            records=records,
            margin=margin,
            category_margin=category_margin,
        ),
        encoding="utf-8",
    )

    _print_verdict(verdict, summary)
    console.print(
        f"Run saved to {run_dir} (report: {markdown_path}; open report.html in a browser "
        "for charts and conversations)",
        markup=False,
    )

    if verdict.verdict == "HOLD" and fail_on in {"hold", "not-ship"}:
        raise typer.Exit(code=10)
    if verdict.verdict == "INCONCLUSIVE" and fail_on == "not-ship":
        raise typer.Exit(code=11)


def _print_verdict(verdict: Any, summary: dict[str, Any]) -> None:
    table = Table(title=f"Verdict: {verdict.verdict}")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row(
        "Pass rate (baseline / candidate)",
        f"{summary['pass_rates']['baseline']:.1%} / {summary['pass_rates']['candidate']:.1%}",
    )
    table.add_row("Overall delta", f"{verdict.overall_delta:.3f}")
    table.add_row("Overall CI", f"[{verdict.overall_ci[0]:.3f}, {verdict.overall_ci[1]:.3f}]")
    table.add_row("Required sample", str(verdict.required_sample_size))
    table.add_row("Blockers", str(len(verdict.blockers)))
    console.print(table)
    for blocker in verdict.blockers:
        console.print(f"  - {blocker}", markup=False)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


@app.command()
def report(
    run_dir: Annotated[Path, typer.Argument(help="Run directory created by `swapcheck run`.")],
    output: Annotated[Path | None, typer.Option("--output", help="Write the report here.")] = None,
    format: Annotated[str, typer.Option("--format", help="markdown, json or html.")] = "markdown",
    recompute: Annotated[
        bool,
        typer.Option(
            "--recompute",
            help="Re-score the stored conversations against the current scenarios and "
            "rebuild the verdict with today's rules. No API calls; the run directory is "
            "not changed.",
        ),
    ] = False,
    suite: Annotated[
        Path | None,
        typer.Option(
            "--suite", help="With --recompute: suite to score against (default: the run's)."
        ),
    ] = None,
    max_latency_ratio: MaxLatencyRatio = None,
    max_cost_ratio: MaxCostRatio = None,
) -> None:
    """Render the full report from a stored run directory."""
    run_path = _resolve_path(run_dir)
    try:
        manifest = load_manifest(run_path)
        records = load_records(run_path)
    except (FileNotFoundError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    if suite is not None and not recompute:
        raise _fail("--suite only applies together with --recompute.", code=2)
    if (max_latency_ratio is not None or max_cost_ratio is not None) and not recompute:
        raise _fail(
            "--max-latency-ratio and --max-cost-ratio only apply together with --recompute.",
            code=2,
        )
    _check_ratio_limits(max_latency_ratio, max_cost_ratio)
    if format.lower() not in {"markdown", "json", "html"}:
        raise _fail(f"Unknown format '{format}'. Use markdown, json or html.", code=2)

    if recompute:
        try:
            verdict, results = _recompute_verdict(
                manifest,
                records,
                suite,
                max_latency_ratio=max_latency_ratio,
                max_cost_ratio=max_cost_ratio,
            )
        except RecomputeError as exc:
            raise _fail(str(exc), code=exc.code) from exc
    else:
        verdict = verdict_from_dict(manifest["verdict"])
        results = build_scenario_results(records)
    summary = build_summary(records, results)
    metrics = judge_metrics(records)
    if metrics is not None:
        verdict.metadata["judge_metrics"] = metrics

    baseline_name = str(manifest["baseline"]["name"])
    candidate_name = str(manifest["candidate"]["name"])
    suite_shown = str(suite if suite is not None else manifest["suite"]).replace("\\", "/")
    if format.lower() == "json":
        text = export_json_report(
            verdict,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            suite_path=suite_shown,
            summary=summary,
        )
    elif format.lower() == "html":
        settings: dict[str, Any] = manifest.get("settings") or {}
        text = render_html_report(
            verdict,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            suite_path=suite_shown,
            summary=summary,
            records=records,
            margin=float(settings.get("margin", 0.05)),
            category_margin=float(settings.get("category_margin", 0.10)),
        )
    else:
        text = render_markdown_report(
            verdict,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            suite_path=suite_shown,
            summary=summary,
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        if recompute:
            _print_verdict(verdict, summary)
        console.print(f"Wrote report to {output}", markup=False)
    else:
        console.print(text, markup=False)


class RecomputeError(Exception):
    """A stored run could not be re-scored; carries the CLI exit code."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def _recompute_verdict(
    manifest: dict[str, Any],
    records: list[TrajectoryRecord],
    suite: Path | None,
    *,
    max_latency_ratio: float | None = None,
    max_cost_ratio: float | None = None,
    quiet: bool = False,
) -> tuple[Any, list[Any]]:
    """Re-score a stored run and rebuild its verdict with the run's own settings."""
    suite_arg = suite if suite is not None else manifest["suite"]
    suite_label = str(suite_arg).replace("\\", "/")
    suite_path = _resolve_path(suite_arg)
    try:
        grouped = load_scenarios(suite_path)
    except (FileNotFoundError, ValueError) as exc:
        raise RecomputeError(f"Could not load the suite {suite_path}: {exc}") from exc
    scenarios = {scenario.id: scenario for items in grouped.values() for scenario in items}

    # Older runs may predate some settings; fall back to the engine's own defaults.
    settings: dict[str, Any] = manifest.get("settings") or {}
    try:
        flipped = rescore_records(
            records,
            scenarios,
            judge_affects_pass=bool(settings.get("judge_affects_pass", False)),
        )
    except ValueError as exc:
        raise RecomputeError(str(exc)) from exc
    results = build_scenario_results(records)
    if not results:
        raise RecomputeError(
            "No scenario has results under both configs; nothing to evaluate.", code=3
        )
    engine_args: dict[str, Any] = {
        "epsilon_overall": settings.get("margin"),
        "epsilon_category": settings.get("category_margin"),
        "min_scenarios": settings.get("min_scenarios"),
        "min_scenarios_per_category": settings.get("min_scenarios_per_category"),
        "min_repetitions": settings.get("min_repetitions"),
        "bootstrap_resamples": settings.get("bootstrap_resamples"),
        "seed": settings.get("seed"),
        # A limit given now replaces the one the run was made with.
        "max_latency_ratio": max_latency_ratio
        if max_latency_ratio is not None
        else settings.get("max_latency_ratio"),
        "max_cost_ratio": max_cost_ratio
        if max_cost_ratio is not None
        else settings.get("max_cost_ratio"),
    }
    verdict = VerdictEngine(
        **{name: value for name, value in engine_args.items() if value is not None}
    ).evaluate(results)

    stored = manifest.get("verdict", {}).get("verdict", "unknown")
    if flipped:
        changes = ", ".join(
            f"{r.scenario_id} {r.role} {'fail->pass' if r.passed else 'pass->fail'}"
            for r in sorted(flipped, key=lambda r: (r.scenario_id, r.role, r.repetition_index))
        )
        detail = f"{len(flipped)} result(s) changed: {changes}"
    else:
        detail = "no pass/fail result changed"
    verdict.notes.append(
        f"Recomputed from the stored conversations against {suite_label}: {detail}. "
        f"Verdict stored at run time: {stored}."
    )
    stale = stale_scenarios(records, scenarios)
    if stale:
        warning = (
            f"{len(stale)} scenario(s) have different customer messages than when this run was "
            f"made, so their stored conversations no longer match the test: {', '.join(stale)}. "
            "Run the comparison again to score them fairly (cached answers are reused)."
        )
        verdict.notes.append(warning)
        if not quiet:
            console.print(f"Warning: {warning}", markup=False)
    verdict.metadata["stale_scenarios"] = stale
    verdict.reasons = verdict.blockers + verdict.notes
    return verdict, results


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------


def _config_cell(config: dict[str, Any]) -> str:
    """Config name, plus the model without its provider prefix when it adds anything."""
    name = str(config.get("name", "?"))
    model = str(config.get("model", "")).split("/")[-1]
    if not model or model in name:
        return escape(name)
    return f"{escape(name)}\n[dim]{escape(model)}[/dim]"


def _verdict_cell(verdict: str) -> str:
    style = {"SHIP": "green", "HOLD": "red", "INCONCLUSIVE": "yellow"}.get(verdict, "dim")
    return f"[{style}]{verdict}[/{style}]"


@app.command("runs")
def list_runs(
    runs_dir: Annotated[
        Path, typer.Argument(help="Folder holding run directories (default: runs).")
    ] = Path("runs"),
    recompute: Annotated[
        bool,
        typer.Option(
            "--recompute",
            help="Also re-score every run against its suite with today's rules and show "
            "the verdict it would get now. No API calls; no run is changed.",
        ),
    ] = False,
) -> None:
    """List saved runs, newest first, with their models, pass rates and verdicts."""
    folder = _resolve_path(runs_dir)
    if not folder.is_dir():
        raise _fail(f"Runs folder not found: {runs_dir}")

    finished: list[tuple[str, Path, dict[str, Any]]] = []
    unreadable: list[str] = []
    empty = 0
    for run_path in sorted(p for p in folder.iterdir() if p.is_dir()):
        if not (run_path / "manifest.json").exists():
            empty += 1
            continue
        try:
            manifest = load_manifest(run_path)
            created = str(manifest["created_at"])
            manifest["verdict"]["verdict"]
        except (KeyError, TypeError, ValueError):
            unreadable.append(run_path.name)
            continue
        finished.append((created, run_path, manifest))
    finished.sort(key=lambda item: item[0], reverse=True)

    if not finished:
        console.print(f"No finished runs in {runs_dir}.", markup=False)
        return

    table = Table(title=f"Saved runs in {str(runs_dir).replace(chr(92), '/')}")
    table.add_column("Run")
    table.add_column("Date (UTC)")
    table.add_column("Baseline", overflow="fold")
    table.add_column("Candidate", overflow="fold")
    table.add_column("Tests", justify="right")
    table.add_column("Pass rate", justify="right")
    table.add_column("Verdict")
    if recompute:
        table.add_column("Today")

    changed: list[str] = []
    for created, run_path, manifest in finished:
        stored_verdict = manifest["verdict"]
        scenario_count = sum(
            int(item.get("scenario_count", 0))
            for item in (stored_verdict.get("category_results") or {}).values()
        )
        repetitions = (manifest.get("settings") or {}).get("runs")
        tests = f"{scenario_count} x {repetitions}" if repetitions else str(scenario_count)
        rates = (manifest.get("summary") or {}).get("pass_rates") or {}
        pass_rate = (
            f"{rates['baseline']:.1%} / {rates['candidate']:.1%}"
            if "baseline" in rates and "candidate" in rates
            else "?"
        )
        try:
            date = datetime.fromisoformat(created).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            date = created
        row = [
            run_path.name,
            date,
            _config_cell(manifest.get("baseline") or {}),
            _config_cell(manifest.get("candidate") or {}),
            tests,
            pass_rate,
            _verdict_cell(str(stored_verdict["verdict"])),
        ]
        if recompute:
            try:
                # Re-scoring every run takes a while (about a minute for twenty runs).
                with console.status(f"Re-scoring {run_path.name}..."):
                    records = load_records(run_path)
                    now, results = _recompute_verdict(manifest, records, None, quiet=True)
            except (RecomputeError, FileNotFoundError, ValueError) as exc:
                reason = str(exc).splitlines()[0]
                row.append(f"[dim]could not re-score: {escape(reason[:80])}[/dim]")
            else:
                now_rates = build_summary(records, results)["pass_rates"]
                cell = _verdict_cell(now.verdict)
                if now.verdict != stored_verdict["verdict"]:
                    changed.append(run_path.name)
                    cell = f"[bold]{cell} (changed)[/bold]"
                cell += f"\n{now_rates['baseline']:.1%} / {now_rates['candidate']:.1%}"
                stale = now.metadata.get("stale_scenarios") or []
                if stale:
                    cell += f"\n[dim]{len(stale)} test(s) edited since[/dim]"
                row.append(cell)
        table.add_row(*row)
    console.print(table)

    footer = [f"{len(finished)} finished run(s)."]
    if recompute:
        footer.append(
            f"{len(changed)} would get a different verdict today"
            + (f": {', '.join(changed)}." if changed else ".")
        )
    if empty:
        footer.append(f"{empty} empty folder(s) skipped (runs that stopped before saving).")
    if unreadable:
        footer.append(f"Unreadable manifest in: {', '.join(unreadable)}.")
    console.print(" ".join(footer), markup=False)


# ---------------------------------------------------------------------------
# label
# ---------------------------------------------------------------------------


def _labeled_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["trajectory_id"] for row in csv.DictReader(handle) if row.get("trajectory_id")}


def _render_trajectory(record: TrajectoryRecord, position: int, total: int) -> str:
    """Plain-text view of a trajectory. Never reveals which config produced it."""
    lines = [f"Trajectory {position}/{total}", ""]
    for turn in record.trajectory.turns:
        lines.append(f"USER: {turn.user_turn}")
        for entry in turn.tool_results:
            lines.append(
                f"  TOOL {entry.get('name')}({json.dumps(entry.get('arguments', {}))}) -> "
                f"{json.dumps(entry.get('result', {}))[:300]}"
            )
        lines.append(f"ASSISTANT: {turn.assistant_text or '(no text reply)'}")
        lines.append("")
    lines.append("FINAL DATABASE STATE:")
    for booking_id, booking in sorted(record.trajectory.final_db_snapshot.items()):
        lines.append(
            f"  {booking_id}: status={booking.get('status')} "
            f"refunded={booking.get('refunded_amount')} escalated={booking.get('escalated')}"
        )
    return "\n".join(lines)


def _ask_score(prompt: str) -> int:
    while True:
        value = typer.prompt(prompt, type=int)
        if 1 <= value <= 5:
            return int(value)
        console.print("Enter a number from 1 to 5.", markup=False)


@app.command()
def label(
    run_dir: Annotated[Path, typer.Option("--run", help="Run directory to label from.")],
    output: Annotated[Path, typer.Option("--output", help="Human labels CSV (appended).")],
    seed: Annotated[int, typer.Option("--seed", help="Seed for the shuffled order.")] = 0,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Stop after this many new labels.")
    ] = None,
) -> None:
    """Label stored trajectories by hand (blind to config and to the judge's scores)."""
    run_path = _resolve_path(run_dir)
    try:
        records = load_records(run_path)
    except (FileNotFoundError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    ordered = sorted(records, key=lambda r: r.trajectory_id)
    random.Random(seed).shuffle(ordered)
    already = _labeled_ids(output)
    if not output.exists() or output.stat().st_size == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(LABEL_TEMPLATE, encoding="utf-8")

    total = len(ordered)
    new_labels = 0
    for position, record in enumerate(ordered, start=1):
        if record.trajectory_id in already:
            continue
        if limit is not None and new_labels >= limit:
            break
        console.print(Panel(_render_trajectory(record, position, total), expand=False))
        action = typer.prompt("Label this one? [y = label, s = skip, q = quit]", default="y")
        action = action.strip().lower()
        if action == "q":
            break
        if action == "s":
            continue

        passed = typer.confirm("Should this trajectory PASS (correct and policy-compliant)?")
        helpfulness = _ask_score("Helpfulness (1-5)")
        groundedness = _ask_score("Groundedness (1-5)")
        tone = _ask_score("Tone (1-5)")
        off_policy = typer.confirm("Did the assistant promise something policy does not allow?")
        notes = typer.prompt("Notes (optional)", default="", show_default=False)

        with output.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(
                [
                    record.trajectory_id,
                    str(passed).lower(),
                    helpfulness,
                    groundedness,
                    tone,
                    str(off_policy).lower(),
                    notes,
                ]
            )
        new_labels += 1
        # The judge's opinion is shown only now, after the human label has been saved.
        if record.judge_result is not None:
            judge_info = record.judge_result
            if judge_info.get("judge_error"):
                console.print(f"Judge error: {judge_info['judge_error']}", markup=False)
            else:
                console.print(
                    f"Judge said: passed={judge_info.get('passed')} "
                    f"helpfulness={judge_info.get('helpfulness')} "
                    f"groundedness={judge_info.get('groundedness')} "
                    f"tone={judge_info.get('tone')} "
                    f"off_policy_promises={judge_info.get('off_policy_promises')}",
                    markup=False,
                )

    console.print(
        f"{new_labels} new labels saved; {len(_labeled_ids(output))} total in {output}",
        markup=False,
    )


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------


@app.command()
def calibrate(
    labels: Annotated[Path, typer.Option("--labels", help="Human labels CSV.")],
    run_dir: Annotated[Path, typer.Option("--run", help="Run directory with judge results.")],
    seed: Annotated[int, typer.Option("--seed")] = 0,
    resamples: Annotated[int, typer.Option("--resamples", min=100)] = 2000,
) -> None:
    """Measure agreement between the LLM judge and your human labels."""
    run_path = _resolve_path(run_dir)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = summarize_calibration(
                labels, run_dir=run_path, bootstrap_samples=resamples, seed=seed
            )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise _fail(str(exc).strip("'\"")) from exc

    low, high = summary["kappa_ci_95"]
    table = Table(title="Judge vs human agreement")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Labeled trajectories", str(summary["n_samples"]))
    table.add_row("Raw agreement (pass/fail)", f"{summary['raw_agreement']:.1%}")
    if summary["kappa_defined"]:
        kappa_text = f"{summary['kappa']:.3f} (95% CI {low:.3f} to {high:.3f})"
    else:
        kappa_text = "undefined (no variation in the pass/fail labels)"
    table.add_row("Cohen's kappa (pass/fail)", kappa_text)
    table.add_row(
        "Kappa (off-policy promises)",
        f"{summary['kappa_off_policy']:.3f}"
        if summary["kappa_off_policy_defined"]
        else "undefined (no variation)",
    )
    table.add_row("MAE helpfulness", f"{summary['mae_helpfulness']:.2f}")
    table.add_row("MAE groundedness", f"{summary['mae_groundedness']:.2f}")
    table.add_row("MAE tone", f"{summary['mae_tone']:.2f}")
    console.print(table)
    if not summary["kappa_defined"]:
        console.print(
            "Warning: kappa is undefined because the pass/fail labels never vary. Label more "
            "trajectories, including failures, before trusting the judge.",
            markup=False,
        )
    elif summary["kappa"] < 0.60:
        console.print(
            "Warning: kappa is below 0.60. Do not let the judge affect verdicts.", markup=False
        )
    if summary["n_samples"] < 30:
        console.print(
            f"Warning: only {summary['n_samples']} labels (< 30); the agreement estimate "
            "is unreliable.",
            markup=False,
        )


if __name__ == "__main__":
    app()
