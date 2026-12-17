"""Self-contained HTML report: verdict, per-group ranges, tables and a conversation viewer.

The page has no external links (no CDN fonts, scripts or images), so it can be opened
offline, emailed or attached to a pull request. Every value taken from a run is
HTML-escaped: conversations contain model output and customer text, which must never
be able to inject markup or script into the page.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from html import escape
from typing import Any

from swapcheck.runs import TrajectoryRecord
from swapcheck.verdict.models import VerdictResult

_STATUS = {
    # status -> (css class, icon, label shown to the reader)
    "SHIP": ("good", "✓", "SHIP"),
    "HOLD": ("critical", "✗", "HOLD"),
    "INCONCLUSIVE": ("warning", "?", "INCONCLUSIVE"),
    "PASS": ("good", "✓", "OK"),
    "FAIL": ("critical", "✗", "Worse"),
    "UNDERPOWERED": ("muted", "–", "Too few tests"),
}

_CSS = """
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --surface-2: #f3f3f3;
  --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0;
  --good: #0aac23; --warning: #fbb315; --critical: #dc3c3d;
  --good-text: #006c10; --critical-text: #b42525;
  --bubble-user: #eef4fd; --bubble-tool: #f3f3f3;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --surface-2: #222222;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced;
    --good-text: #53c556; --critical-text: #eb6263;
    --bubble-user: #17263a; --bubble-tool: #242424;
  }
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root {
  background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
  padding: 32px 20px 64px;
}
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 0 0 12px; }
.sub { color: var(--text-secondary); margin: 0; }
.card {
  background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 10px; padding: 20px; margin-top: 20px;
}
.badge {
  display: inline-flex; align-items: center; gap: 6px; font-weight: 600;
  border-radius: 999px; padding: 2px 10px 2px 8px; font-size: 13px;
  border: 1px solid var(--border); background: var(--surface-2);
}
.badge .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.badge.good .dot { background: var(--good); }
.badge.warning .dot { background: var(--warning); }
.badge.critical .dot { background: var(--critical); }
.badge.muted .dot { background: var(--axis); }
.verdict-row { display: flex; flex-wrap: wrap; gap: 16px; align-items: stretch; }
.hero { font-size: 48px; font-weight: 600; line-height: 1.1; margin: 4px 0; }
.tiles { display: flex; flex-wrap: wrap; gap: 28px; margin-left: auto; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 24px; font-weight: 600; }
.reasons { margin: 12px 0 0; padding-left: 20px; }
.reasons li { margin: 2px 0; }
.reasons .kind { font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--grid); }
th { color: var(--text-secondary); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
@media (max-width: 800px) { .grid2 { grid-template-columns: 1fr; } .tiles { margin-left: 0; } }
svg { display: block; max-width: 820px; }
svg text { fill: var(--text-primary); font-size: 13px; }
svg .tick { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
svg .gridline { stroke: var(--grid); stroke-width: 1; }
svg .zero { stroke: var(--axis); stroke-width: 1; }
svg .margin { stroke: var(--critical); stroke-width: 2; }
svg .ci { stroke: var(--series-1); stroke-width: 2; stroke-linecap: round; }
svg .est { fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }
svg .row-hit { fill: transparent; }
svg .row-hit:hover { fill: var(--surface-2); }
.legend { display: flex; gap: 18px; flex-wrap: wrap; color: var(--text-secondary); font-size: 13px; margin-top: 8px; }
.key { display: inline-block; vertical-align: middle; margin-right: 6px; }
.key.ci { width: 18px; height: 2px; background: var(--series-1); }
.key.est { width: 10px; height: 10px; border-radius: 50%; background: var(--series-1); }
.key.margin { width: 2px; height: 12px; background: var(--critical); }
.key.zero { width: 1px; height: 12px; background: var(--axis); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
.controls button {
  font: inherit; font-size: 13px; padding: 4px 12px; border-radius: 999px; cursor: pointer;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text-primary);
}
.controls button[aria-pressed="true"] { background: var(--text-primary); color: var(--surface-1); }
.controls input {
  font: inherit; font-size: 14px; padding: 4px 10px; border-radius: 6px; min-width: 220px;
  border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary);
}
.count { color: var(--text-secondary); font-size: 13px; margin-left: auto; }
details.scn { border-top: 1px solid var(--grid); }
details.scn > summary {
  cursor: pointer; padding: 8px 4px; display: flex; gap: 12px; align-items: center; list-style: none;
}
details.scn > summary::-webkit-details-marker { display: none; }
details.scn > summary::before { content: "▸"; color: var(--text-secondary); width: 10px; }
details.scn[open] > summary::before { content: "▾"; }
.scn-id { font-weight: 600; min-width: 90px; }
.scn-cat { color: var(--text-secondary); font-size: 13px; flex: 1; }
.res { font-size: 13px; font-weight: 600; min-width: 110px; }
.res.pass { color: var(--good-text); }
.res.fail { color: var(--critical-text); }
.side { min-width: 0; }
.side h3 { font-size: 14px; margin: 8px 0; }
.rep { color: var(--text-secondary); font-size: 12px; margin: 10px 0 4px; }
.msg { border-radius: 8px; padding: 8px 10px; margin: 6px 0; white-space: pre-wrap; overflow-wrap: anywhere; }
.msg .who { display: block; font-size: 12px; color: var(--text-secondary); font-weight: 600; }
.msg.user { background: var(--bubble-user); }
.msg.agent { background: var(--surface-1); border: 1px solid var(--border); }
.msg.tool { background: var(--bubble-tool); font-family: ui-monospace, Consolas, monospace; font-size: 12.5px; }
.msg.tool .ok { color: var(--good-text); }
.msg.tool .err { color: var(--critical-text); }
.problems { margin: 8px 0 4px; padding-left: 18px; font-size: 13px; }
.problems .sev { font-weight: 600; }
.problems .sev.critical { color: var(--critical-text); }
.empty { color: var(--text-secondary); font-style: italic; }
footer { color: var(--text-secondary); font-size: 12px; margin-top: 24px; text-align: center; }
"""

_JS = """
(() => {
  const items = Array.from(document.querySelectorAll('details.scn'));
  const buttons = Array.from(document.querySelectorAll('.controls button'));
  const search = document.getElementById('scn-search');
  const count = document.getElementById('scn-count');
  let filter = 'all';
  function apply() {
    const q = search.value.trim().toLowerCase();
    let shown = 0;
    for (const el of items) {
      const okFilter = filter === 'all' || el.dataset.tags.split(' ').includes(filter);
      const okSearch = !q || el.dataset.search.includes(q);
      el.hidden = !(okFilter && okSearch);
      if (!el.hidden) shown++;
    }
    count.textContent = shown + ' of ' + items.length + ' scenarios';
  }
  for (const b of buttons) {
    b.addEventListener('click', () => {
      filter = b.dataset.filter;
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === b));
      apply();
    });
  }
  search.addEventListener('input', apply);
  apply();
})();
"""


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _pp(value: float) -> str:
    """A difference in pass rate, as signed percentage points."""
    points = value * 100
    if abs(points) < 0.05:
        return "0"
    return f"{points:+.1f}"


def _badge(status: str) -> str:
    css, icon, label = _STATUS.get(status, ("muted", "–", status))
    return f'<span class="badge {css}"><span class="dot"></span>{_e(icon)} {_e(label)}</span>'


def _overall_status(ci: tuple[float, float], margin: float) -> str:
    if ci[0] >= -margin:
        return "PASS"
    if ci[1] < -margin:
        return "FAIL"
    return "INCONCLUSIVE"


def _nice_step(span: float) -> float:
    raw = span / 6
    magnitude = 10.0 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if raw <= factor * magnitude:
            return factor * magnitude
    return 10 * magnitude


def _range_chart(rows: list[dict[str, Any]]) -> str:
    """Interval chart: one row per scope, a dot at the estimate and a line for the range."""
    lows = [float(r["ci"][0]) for r in rows] + [-float(r["margin"]) for r in rows] + [-0.1]
    highs = [float(r["ci"][1]) for r in rows] + [0.1]
    lo, hi = min(lows), max(highs)
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    step = _nice_step(hi - lo)

    label_w, right_pad, width = 230, 24, 760
    row_h, top, bottom = 38, 8, 30
    plot_w = width - label_w - right_pad
    height = top + row_h * len(rows) + bottom

    def x(value: float) -> float:
        return label_w + (value - lo) / (hi - lo) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Likely change in pass rate per group, in percentage points">'
    ]
    tick = math.ceil(lo / step) * step
    while tick <= hi + 1e-9:
        tx = x(tick)
        parts.append(
            f'<line class="gridline" x1="{tx:.1f}" x2="{tx:.1f}" y1="{top}" '
            f'y2="{height - bottom}"/>'
            f'<text class="tick" x="{tx:.1f}" y="{height - 10}" text-anchor="middle">'
            f"{_e(_pp(tick))}</text>"
        )
        tick += step
    zx = x(0.0)
    parts.append(
        f'<line class="zero" x1="{zx:.1f}" x2="{zx:.1f}" y1="{top}" y2="{height - bottom}"/>'
    )

    for i, row in enumerate(rows):
        y0 = top + i * row_h
        cy = y0 + row_h / 2
        low, high = row["ci"]
        tip = (
            f"{row['name']}: likely change {_pp(row['estimate'])} points, range "
            f"{_pp(low)} to {_pp(high)}; must stay above {_pp(-row['margin'])}. "
            f"{row['detail']}"
        )
        mx = x(-row["margin"])
        parts.append(
            f"<g><title>{_e(tip)}</title>"
            f'<rect class="row-hit" x="0" y="{y0}" width="{width}" height="{row_h}" rx="4"/>'
            f'<text x="8" y="{cy + 4:.1f}" font-weight="{600 if row["bold"] else 400}">'
            f"{_e(row['name'])}</text>"
            f'<line class="margin" x1="{mx:.1f}" x2="{mx:.1f}" y1="{cy - 9:.1f}" y2="{cy + 9:.1f}"/>'
        )
        if row["powered"]:
            parts.append(
                f'<line class="ci" x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>'
                f'<circle class="est" cx="{x(row["estimate"]):.1f}" cy="{cy:.1f}" r="6"/>'
            )
        else:
            parts.append(
                f'<text class="tick" x="{zx + 8:.1f}" y="{cy + 4:.1f}">too few tests for a range</text>'
            )
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def _tool_line(call: dict[str, Any]) -> str:
    name = call.get("name", "?")
    args = call.get("arguments") or {}
    arg_text = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
    line = f"{_e(name)}({_e(arg_text)})"
    result = call.get("result")
    if isinstance(result, dict):
        if result.get("success"):
            line += ' <span class="ok">→ ok</span>'
        else:
            line += f' <span class="err">→ {_e(result.get("error") or "failed")}</span>'
    return f'<div class="msg tool"><span class="who">Tool call</span>{line}</div>'


def _conversation(record: TrajectoryRecord) -> str:
    parts: list[str] = []
    for turn in record.trajectory.turns:
        parts.append(
            f'<div class="msg user"><span class="who">Customer</span>{_e(turn.user_turn)}</div>'
        )
        # Results carry the call's name and arguments plus its outcome; older runs may lack them.
        for call in turn.tool_results or turn.tool_calls:
            parts.append(_tool_line(call))
        if turn.assistant_text:
            parts.append(
                f'<div class="msg agent"><span class="who">Agent</span>'
                f"{_e(turn.assistant_text)}</div>"
            )
    if not record.trajectory.turns:
        parts.append('<p class="empty">No conversation recorded.</p>')

    problems: list[str] = []
    for violation in record.score.policy_violations:
        problems.append(
            f'<li><span class="sev {_e(violation.severity)}">{_e(violation.severity)}</span> '
            f"{_e(violation.rule_id)}: {_e(violation.detail)}</li>"
        )
    listed = {f"[{v.rule_id}] {v.detail}" for v in record.score.policy_violations}
    for reason in record.score.failure_reasons:
        if reason not in listed:
            problems.append(f"<li>{_e(reason)}</li>")
    if not record.passed and not problems and record.judge_result:
        problems.append("<li>The judge rated this conversation as failing.</li>")
    if problems:
        parts.append(
            f'<div class="rep">What went wrong</div><ul class="problems">{"".join(problems)}</ul>'
        )
    return "".join(parts)


def _side(role_label: str, name: str, records: list[TrajectoryRecord]) -> str:
    parts = [f'<div class="side"><h3>{_e(role_label)}: {_e(name)}</h3>']
    if not records:
        parts.append('<p class="empty">Not run.</p>')
    for record in records:
        result = "pass" if record.passed else "fail"
        label = "✓ passed" if record.passed else "✗ failed"
        heading = f"Run {record.repetition_index + 1} · " if len(records) > 1 else ""
        parts.append(f'<div class="rep">{heading}<span class="res {result}">{label}</span></div>')
        parts.append(_conversation(record))
    parts.append("</div>")
    return "".join(parts)


def _result_text(records: list[TrajectoryRecord]) -> tuple[str, str]:
    if not records:
        return "fail", "–"
    passed = sum(r.passed for r in records)
    if len(records) == 1:
        return ("pass", "✓ pass") if passed else ("fail", "✗ fail")
    css = "pass" if passed == len(records) else "fail"
    return css, f"{passed}/{len(records)} pass"


def _conversations(
    records: Sequence[TrajectoryRecord], baseline_name: str, candidate_name: str
) -> str:
    by_scenario: dict[str, dict[str, list[TrajectoryRecord]]] = defaultdict(
        lambda: {"baseline": [], "candidate": []}
    )
    categories: dict[str, str] = {}
    for record in sorted(records, key=lambda r: (r.scenario_id, r.repetition_index)):
        by_scenario[record.scenario_id].setdefault(record.role, []).append(record)
        categories[record.scenario_id] = record.category

    rows: list[str] = []
    counts: defaultdict[str, int] = defaultdict(int)
    for scenario_id in sorted(by_scenario):
        sides = by_scenario[scenario_id]
        base, cand = sides["baseline"], sides["candidate"]
        base_rate = sum(r.passed for r in base) / len(base) if base else 0.0
        cand_rate = sum(r.passed for r in cand) / len(cand) if cand else 0.0
        tags = []
        if cand_rate < base_rate:
            tags.append("worse")
        if cand_rate > base_rate:
            tags.append("better")
        if base_rate < 1 or cand_rate < 1:
            tags.append("any-fail")
        for tag in tags:
            counts[tag] += 1
        base_css, base_text = _result_text(base)
        cand_css, cand_text = _result_text(cand)
        category = categories[scenario_id]
        rows.append(
            f'<details class="scn" data-tags="{" ".join(tags)}" '
            f'data-search="{_e((scenario_id + " " + category).lower())}">'
            f'<summary><span class="scn-id">{_e(scenario_id)}</span>'
            f'<span class="scn-cat">{_e(category)}</span>'
            f'<span class="res {base_css}">Baseline {base_text}</span>'
            f'<span class="res {cand_css}">Candidate {cand_text}</span></summary>'
            f'<div class="grid2">{_side("Baseline", baseline_name, base)}'
            f"{_side('Candidate', candidate_name, cand)}</div></details>"
        )

    total = len(by_scenario)
    filters = [
        ("all", f"All ({total})"),
        ("worse", f"Candidate worse ({counts['worse']})"),
        ("better", f"Candidate better ({counts['better']})"),
        ("any-fail", f"Any failure ({counts['any-fail']})"),
    ]
    buttons = "".join(
        f'<button type="button" data-filter="{key}" aria-pressed="{str(key == "all").lower()}">'
        f"{_e(label)}</button>"
        for key, label in filters
    )
    return (
        '<section class="card"><h2>Conversations</h2>'
        f'<div class="controls">{buttons}'
        '<input id="scn-search" type="search" placeholder="Search by scenario or group" '
        'aria-label="Search scenarios">'
        f'<span class="count" id="scn-count">{total} scenarios</span></div>'
        f"{''.join(rows)}</section>"
    )


def render_html_report(
    verdict: VerdictResult,
    *,
    baseline_name: str,
    candidate_name: str,
    suite_path: str,
    summary: dict[str, Any],
    records: Sequence[TrajectoryRecord],
    margin: float = 0.05,
    category_margin: float = 0.10,
) -> str:
    """Render one self-contained HTML page for a run."""
    pass_rates = summary.get("pass_rates", {})
    base_rate = float(pass_rates.get("baseline", 0.0))
    cand_rate = float(pass_rates.get("candidate", 0.0))

    # --- Verdict card
    reasons = [("Blocker", r) for r in verdict.blockers] + [("Note", r) for r in verdict.notes]
    reason_html = "".join(
        f'<li><span class="kind">{kind}:</span> {_e(text)}</li>' for kind, text in reasons
    )
    ci = verdict.overall_ci
    verdict_card = (
        '<section class="card"><div class="verdict-row"><div>'
        f'<div class="sub">Verdict</div>{_badge(verdict.verdict)}'
        f'<div class="hero">{_e(_pp(verdict.overall_delta))} pts</div>'
        f'<div class="sub">Likely change in pass rate: {_e(_pp(ci[0]))} to {_e(_pp(ci[1]))} '
        "points</div></div>"
        '<div class="tiles">'
        f'<div class="tile"><div class="label">Baseline pass rate</div>'
        f'<div class="value">{base_rate:.1%}</div></div>'
        f'<div class="tile"><div class="label">Candidate pass rate</div>'
        f'<div class="value">{cand_rate:.1%}</div></div>'
        f'<div class="tile"><div class="label">Scenarios</div>'
        f'<div class="value">{len({r.scenario_id for r in records})}</div></div>'
        "</div></div>"
        f"{f'<ul class=reasons>{reason_html}</ul>' if reason_html else ''}</section>"
    )

    # --- Range chart and the same numbers as a table
    chart_rows: list[dict[str, Any]] = [
        {
            "name": "Overall",
            "estimate": verdict.overall_delta,
            "ci": tuple(ci),
            "margin": margin,
            "powered": True,
            "bold": True,
            "status": _overall_status((ci[0], ci[1]), margin),
            "detail": "",
        }
    ]
    category_rates = summary.get("category_pass_rates", {})
    for name, result in sorted(verdict.category_results.items()):
        chart_rows.append(
            {
                "name": name,
                "estimate": result.estimate,
                "ci": tuple(result.ci),
                "margin": category_margin,
                "powered": result.powered,
                "bold": False,
                "status": result.status,
                "detail": f"{result.scenario_count} scenarios.",
            }
        )
    table_rows = []
    for row in chart_rows:
        rates = (
            {"baseline": base_rate, "candidate": cand_rate}
            if row["name"] == "Overall"
            else category_rates.get(row["name"], {})
        )
        ci_text = f"{_pp(row['ci'][0])} to {_pp(row['ci'][1])}" if row["powered"] else "–"
        table_rows.append(
            f"<tr><td>{'<b>Overall</b>' if row['bold'] else _e(row['name'])}</td>"
            f'<td class="num">{rates.get("baseline", 0.0):.1%}</td>'
            f'<td class="num">{rates.get("candidate", 0.0):.1%}</td>'
            f'<td class="num">{_e(_pp(row["estimate"]))}</td>'
            f'<td class="num">{_e(ci_text)}</td>'
            f'<td class="num">{_e(_pp(-row["margin"]))}</td>'
            f"<td>{_badge(row['status'])}</td></tr>"
        )
    chart_card = (
        '<section class="card"><h2>Likely change in pass rate, by group</h2>'
        '<p class="sub">Each line is the likely range of the candidate\'s change, in percentage '
        "points. A group is safe when its whole range sits to the right of its red marker "
        f"(the allowed drop: {_pp(-margin)} overall, {_pp(-category_margin)} per group). "
        "Hover a row for its numbers.</p>"
        f"{_range_chart(chart_rows)}"
        '<div class="legend"><span><span class="key est"></span>Most likely change</span>'
        '<span><span class="key ci"></span>Likely range</span>'
        '<span><span class="key margin"></span>Largest allowed drop</span>'
        '<span><span class="key zero"></span>No change</span></div>'
        '<table style="margin-top:16px"><thead><tr><th>Group</th><th class="num">Baseline</th>'
        '<th class="num">Candidate</th><th class="num">Change (pts)</th>'
        '<th class="num">Likely range</th><th class="num">Allowed drop</th><th>Status</th>'
        f"</tr></thead><tbody>{''.join(table_rows)}</tbody></table></section>"
    )

    # --- Cost, latency and tokens
    cost, latency, tokens = verdict.cost_summary, verdict.latency_summary, verdict.token_totals

    def pair(label: str, base: str, cand: str) -> str:
        return f'<tr><td>{label}</td><td class="num">{base}</td><td class="num">{cand}</td></tr>'

    cost_rows = []
    if cost:
        cost_rows.append(
            pair(
                "Total cost",
                f"${cost['baseline']['total_cost']:.4f}",
                f"${cost['candidate']['total_cost']:.4f}",
            )
        )
    if latency:
        cost_rows.append(
            pair(
                "Time per conversation, median / slowest 5% (s)",
                f"{latency['baseline']['median'] / 1000:.1f} / {latency['baseline']['p95'] / 1000:.1f}",
                f"{latency['candidate']['median'] / 1000:.1f} / {latency['candidate']['p95'] / 1000:.1f}",
            )
        )
    if tokens:
        for key, label in (
            ("prompt_tokens", "Input tokens"),
            ("completion_tokens", "Output tokens"),
        ):
            cost_rows.append(
                pair(label, f"{tokens['baseline'][key]:,}", f"{tokens['candidate'][key]:,}")
            )
    limits = verdict.metadata.get("limits") or {}
    for key, label in (("latency", "Median time"), ("cost", "Total cost")):
        item = limits.get(key)
        if not item:
            continue
        ratio = item.get("ratio")
        if ratio is None:
            ratio_text = "baseline was 0" if item.get("status") == "FAIL" else "n/a"
        else:
            ratio_text = f"{ratio:.2f}&times;"
        if item.get("limit") is None:
            status = ""
        else:
            status = " &middot; " + {
                "PASS": _badge("PASS") + f" limit {item['limit']:g}&times;",
                "FAIL": _badge("FAIL") + f" over the {item['limit']:g}&times; limit",
            }.get(str(item.get("status")), "not checked (no data)")
        cost_rows.append(
            f"<tr><td>{label}, candidate &divide; baseline</td>"
            f'<td class="num" colspan="2">{ratio_text}{status}</td></tr>'
        )
    cost_card = (
        '<section class="card"><h2>Cost, speed and tokens</h2><table><thead><tr><th></th>'
        '<th class="num">Baseline</th><th class="num">Candidate</th></tr></thead>'
        f"<tbody>{''.join(cost_rows)}</tbody></table></section>"
        if cost_rows
        else ""
    )

    title = f"SwapCheck: {baseline_name} vs {candidate_name}"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">"
        f"<title>{_e(title)}</title><style>{_CSS}</style></head>"
        '<body><div class="viz-root"><main>'
        f"<h1>{_e(baseline_name)} → {_e(candidate_name)}</h1>"
        f'<p class="sub">Baseline → candidate · scenario suite {_e(suite_path)}</p>'
        f"{verdict_card}{chart_card}{cost_card}"
        f"{_conversations(records, baseline_name, candidate_name)}"
        "<footer>Made by SwapCheck. This file is self-contained: it loads nothing from the "
        "internet.</footer>"
        f"</main></div><script>{_JS}</script></body></html>\n"
    )
