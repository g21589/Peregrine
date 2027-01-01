"""Write the results of `python -m acceptance bench` into the README, as tables.

    python -m acceptance.tables REPORT...

Each report is a file that `--out` made. The tables replace what is between the two markers.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path

from acceptance.bench import EAGER_MEMORY_LIMIT, ROOT, Outcome
from acceptance.operations import OPERATIONS, SECTIONS
from acceptance.queries import QUERIES
from acceptance.tpch import TPCH_QUERIES

START, END = "<!-- comparison: start -->", "<!-- comparison: end -->"
PROGRAMS = "Whole programs"
TPCH = "The 22 queries of TPC-H"

SUMMARY = (
    "| | Memory saved (median) | Save 80% or more | Speed (median) | Slower |\n"
    "|---|--:|--:|--:|--:|"
)
HEADER = (
    "| {} | Polars MB | Peregrine MB | Saved | Polars s | Peregrine s | Speed |\n"
    "|---|--:|--:|--:|--:|--:|--:|"
)


def _groups(outcomes: dict[str, Outcome]) -> dict[str, dict[str, Outcome]]:
    """The rows of each table, by its title. Rows are known by their code or their name."""
    groups = {}
    for section in SECTIONS:
        title = section.title
        if section.template != "{}":
            title += f", `{section.template.format('…')}`"
        groups[title] = {_cell(code): outcomes.get(name) for name, code, _ in section}
    for title, queries in ((PROGRAMS, QUERIES), (TPCH, TPCH_QUERIES)):
        groups[title] = {f"`{name}`": outcomes.get(name) for name in queries}
    groups = {title: {k: o for k, o in rows.items() if o} for title, rows in groups.items()}
    return {title: rows for title, rows in groups.items() if rows}


def _cell(code: str) -> str:
    return f"`{code}`".replace("|", "\\|")  # It would end the cell, even in code.


def _speed(o: Outcome) -> float:
    return o.baseline_s / o.candidate_s


def _bold(text: str, condition: bool) -> str:
    return f"**{text}**" if condition else text


def _percent(share: float) -> str:
    return f"{round(share * 100)}%"  # Not `-0%`.


def _row(label: str, o: Outcome) -> str:
    if math.isnan(o.baseline_mb):
        return f"| {label} | out of memory | {o.candidate_mb:,.0f} | | | {o.candidate_s:.2f} | |"
    return (
        f"| {label} | {o.baseline_mb:,.0f} | {o.candidate_mb:,.0f} "
        f"| {_bold(_percent(o.saved), 'memory' in o.failures)} "
        f"| {o.baseline_s:.2f} | {o.candidate_s:.2f} "
        f"| {_bold(f'{_speed(o):.1f}×', 'speed' in o.failures)} |"
    )


def _summary(title: str, outcomes: list[Outcome]) -> str:
    rows = [o for o in outcomes if not math.isnan(o.baseline_mb)]
    eager = [o for o in rows if o.eager]
    # Lazy Polars does not hold the table in memory either, so there is no goal for it.
    reached = sum(o.saved >= 1 - EAGER_MEMORY_LIMIT for o in eager)
    return (
        f"| {title} "
        f"| {_percent(statistics.median(o.saved for o in eager or rows))} "
        f"| {f'{reached} of {len(eager)}' if eager else 'no goal'} "
        f"| {statistics.median(map(_speed, rows)):.1f}× "
        f"| {sum('speed' in o.failures for o in rows)} of {len(rows)} |"
    )


def _list(outcomes: Iterable[Outcome]) -> list[str]:
    return [f"- `{OPERATIONS[o.query].code}`" for o in outcomes]


def render(outcomes: dict[str, Outcome]) -> str:
    groups = _groups(outcomes)
    single = [o for name, o in outcomes.items() if name in OPERATIONS and o.eager]
    lines = [SUMMARY]
    lines += [_summary(title, list(rows.values())) for title, rows in groups.items()]
    lines += [_summary("**All single operations, except lazy queries**", single)]
    # Those that take little themselves have nothing to save.
    greedy = [o for o in single if o.saved < 0.5 and o.baseline_mb >= 500]
    slow = [o for o in single if "speed" in o.failures and _speed(o) <= 1 / 1.5]
    if greedy:
        text = "operations save less than half of the memory that Polars takes, the least first:"
        rows = _list(sorted(greedy, key=lambda o: o.saved))
        lines += ["", f"{len(greedy)} {text}", "", *rows]
    if slow:
        text = "operations take at least 1.5 times as long as with Polars, the slowest first:"
        lines += ["", f"{len(slow)} {text}", "", *_list(sorted(slow, key=_speed))]
    else:
        text = "No operation takes 1.5 times as long as with Polars, and more than 50 ms longer."
        lines += ["", text]
    lines += ["", "All results:"]
    for title, rows in groups.items():
        kind = "Program" if title in {PROGRAMS, TPCH} else "Operation"
        lines += ["", "<details>", f"<summary><b>{_html(title)}</b> ({len(rows)})</summary>", ""]
        lines += [HEADER.format(kind), *(_row(label, o) for label, o in rows.items())]
        lines += ["", "</details>"]
    return "\n".join(lines)


def _html(title: str) -> str:
    """Markdown does not work in a `<summary>`."""
    parts = title.split("`")
    return "".join(f"<code>{part}</code>" if i % 2 else part for i, part in enumerate(parts))


def main(reports: list[str]) -> None:
    outcomes = {}
    for report in reports:
        for o in json.loads(Path(report).read_text())["outcomes"]:
            outcomes[o["query"]] = Outcome(**o)
    readme = ROOT / "README.md"
    before, rest = readme.read_text().split(START)
    _, after = rest.split(END)
    readme.write_text(f"{before}{START}\n\n{render(outcomes)}\n\n{END}{after}")


if __name__ == "__main__":
    main(sys.argv[1:])
