"""Write the results of `python -m acceptance bench --lazy` into the README, the page for PyPI and
docs/benchmarks.md.

    python -m acceptance.tables REPORT...

Each report is a file that `--out` made. What is between two markers is replaced, and the picture in
docs/benchmarks/ too.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path

from acceptance import chart
from acceptance.bench import EAGER_MEMORY_LIMIT, ROOT, TIME_LIMIT, TIME_NOISE_SECONDS, Outcome
from acceptance.operations import OPERATIONS, SECTIONS
from acceptance.queries import QUERIES
from acceptance.tpch import TPCH_QUERIES

PROGRAMS = "Whole programs"
TPCH = "The 22 queries of TPC-H"
LAZY_SECTION = "Lazy queries"

# What the README shows: common operations of each kind, also some that save little.
HEADLINES = {
    "pl.read_parquet": "Read a Parquet file",
    "pl.read_csv": "Read a CSV file",
    "DataFrame.filter": "Filter rows",
    "DataFrame.with_columns": "Add a column",
    "GroupBy.agg": "Group by, 500 groups",
    "GroupBy.agg:4": "Group by, 5 million text keys",
    "few.agg:3": "Median of each group",
    "DataFrame.join": "Join with 4 million rows",
    "DataFrame.sort": "Sort",
    "DataFrame.unique:2": "Remove duplicates",
    "Expr.over:2": "Window function",
    "Expr.rolling_mean": "Moving average",
    "Expr.str.contains": "Search text with a regular expression",
    "DataFrame.write_parquet": "Write a Parquet file",
    "DataFrame.to_pandas": "Convert to pandas",
}
# Marks a number that is worse than with Polars.
WORSE = " ▲"

PICTURE = ("DataFrame.filter", "GroupBy.agg:4", "DataFrame.join", "DataFrame.sort", "Expr.over:2")

# More than this is not noise. The same as for lazy queries in `bench`.
MEMORY_LIMIT, MEMORY_NOISE_MB = 1.10, 32


def _greater(a: float, b: float, factor: float, noise: float) -> bool:
    return a > b * factor + noise


def _more_memory(o: Outcome) -> bool:
    """Whether Peregrine takes more memory than a LazyFrame of Polars."""
    return o.lazy_mb is not None and _greater(
        o.candidate_mb, o.lazy_mb, MEMORY_LIMIT, MEMORY_NOISE_MB
    )


def _slower(o: Outcome, than: float | None) -> bool:
    return than is not None and _greater(o.candidate_s, than, TIME_LIMIT, TIME_NOISE_SECONDS)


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


def _bold(text: str, condition: bool) -> str:
    return f"**{text}**" if condition else text


def _number(value: float | None, digits: int) -> str:
    """A number of a table: a dash if there is no such way to write it."""
    if value is None:
        return "–"
    return "failed" if math.isnan(value) else f"{value:,.{digits}f}"


def _table(title: str, rows: dict[str, Outcome]) -> list[str]:
    """Marks what takes more memory than a LazyFrame of Polars, or longer than either."""
    if title == LAZY_SECTION:
        ways = [("Polars", "baseline"), ("Peregrine", "candidate")]
    else:
        ways = [("DataFrame", "baseline"), ("LazyFrame", "lazy"), ("Peregrine", "candidate")]
        if title in {PROGRAMS, TPCH}:
            rows = {label: o for label, o in rows.items() if o.eager}
            ways.append(("Peregrine, lazy", "candidate_lazy"))
    kind = "Program" if title == PROGRAMS else "Query" if title == TPCH else "Operation"
    heads = [f"{name} {unit}" for unit in ("MB", "s") for name, _ in ways]
    lines = [f"| {kind} | {' | '.join(heads)} |", "|---|" + "--:|" * len(heads)]
    for label, o in rows.items():
        cells = []
        for unit, digits in (("mb", 0), ("s", 2)):
            for _, way in ways:
                text = _number(getattr(o, f"{way}_{unit}"), digits)
                worse = _more_memory(o) if unit == "mb" else _slower(o, o.baseline_s)
                worse |= unit == "s" and _slower(o, o.lazy_s)
                cells.append(text + WORSE * (way == "candidate" and worse))
        lines.append(f"| {label} | {' | '.join(cells)} |")
    return lines


def _saved(outcomes: Iterable[Outcome], than: str) -> list[float]:
    """What Peregrine saves of the memory that Polars takes, for each operation that has both."""
    pairs = [(o.candidate_mb, getattr(o, f"{than}_mb")) for o in outcomes]
    return [1 - a / b for a, b in pairs if b is not None and not math.isnan(a + b)]


def _speed(outcomes: Iterable[Outcome], than: str) -> list[float]:
    pairs = [(o.candidate_s, getattr(o, f"{than}_s")) for o in outcomes]
    return [b / a for a, b in pairs if b is not None and not math.isnan(a + b)]


def _median(values: list[float], form: str) -> str:
    if not values:
        return "–"
    value = statistics.median(values)
    if form != "%":
        return f"{value:.1f}×"
    return f"{round(value * 100)}%" if value >= -0.005 else f"{round(-value * 100)}% more"


def _summary_row(title: str, outcomes: list[Outcome]) -> str:
    if title == LAZY_SECTION:  # There, the baseline is a LazyFrame.
        cells = ["–", _median(_saved(outcomes, "baseline"), "%")]
        cells += ["–", _median(_speed(outcomes, "baseline"), "×")]
    else:
        outcomes = [o for o in outcomes if o.eager]
        cells = [_median(_saved(outcomes, way), "%") for way in ("baseline", "lazy")]
        cells += [_median(_speed(outcomes, way), "×") for way in ("baseline", "lazy")]
    return f"| {title} | {len(outcomes)} | {' | '.join(cells)} |"


def _list(title: str, outcomes: list[Outcome]) -> list[str]:
    if not outcomes:
        return []
    rows = (f"- {_cell(OPERATIONS[o.query].code)}" for o in outcomes)
    return ["", "<details>", f"<summary>{title}</summary>", "", *rows, "", "</details>"]


def results(outcomes: dict[str, Outcome]) -> str:
    """All results, for docs/benchmarks.md."""
    groups = _groups(outcomes)
    single = [o for name, o in outcomes.items() if name in OPERATIONS and o.eager]
    lazy = [o for o in single if o.lazy_mb is not None]
    lines = [
        "| | Number | Less memory than DataFrame | Less memory than LazyFrame "
        "| Speed, DataFrame = 1 | Speed, LazyFrame = 1 |",
        "|---|--:|--:|--:|--:|--:|",
        *(_summary_row(title, list(rows.values())) for title, rows in groups.items()),
        _summary_row("**All single operations, except lazy queries**", single),
    ]
    limit = 1 - EAGER_MEMORY_LIMIT
    reached = sum(o.saved >= limit for o in single)
    slower = sum(_slower(o, o.baseline_s) for o in single)
    factor, noise = TIME_LIMIT, TIME_NOISE_SECONDS
    faster = sum(_greater(o.lazy_s, o.candidate_s, factor, noise) for o in lazy)
    lines += [
        "",
        f"Of the {len(single)} single operations, {reached} take at least {limit:.0%} less memory "
        f"than with a DataFrame of Polars, and {slower or 'none'} take{'s' if slower == 1 else ''} "
        f"longer. {len(lazy)} of them can be written with a LazyFrame. Compared with that, {faster} "
        f"are faster in Peregrine, {sum(_slower(o, o.lazy_s) for o in lazy)} take longer, and "
        f"{sum(map(_more_memory, lazy))} take more memory, by more than what counts as noise.",
    ]
    lines += _list(
        f"The {sum(map(_more_memory, lazy))} that take more memory than with a LazyFrame of Polars, "
        "the largest difference first",
        sorted(filter(_more_memory, lazy), key=lambda o: o.lazy_mb - o.candidate_mb),
    )
    lines += _list(
        f"The {sum(_slower(o, o.lazy_s) for o in lazy)} that take longer than with a LazyFrame of "
        "Polars, the largest difference first",
        sorted((o for o in lazy if _slower(o, o.lazy_s)), key=lambda o: o.lazy_s / o.candidate_s),
    )
    lines += _list(
        "Those that take longer than with a DataFrame of Polars, the largest difference first",
        sorted(
            (o for o in single if _slower(o, o.baseline_s)),
            key=lambda o: o.baseline_s / o.candidate_s,
        ),
    )
    for title, rows in groups.items():
        count = sum(o.eager or title == LAZY_SECTION for o in rows.values())
        lines += ["", "<details>", f"<summary><b>{_html(title)}</b> ({count})</summary>", ""]
        lines += [*_table(title, rows), "", "</details>"]
    return "\n".join(lines)


def _html(title: str) -> str:
    """Markdown does not work in a `<summary>`."""
    parts = title.split("`")
    return "".join(f"<code>{part}</code>" if i % 2 else part for i, part in enumerate(parts))


def _both(mb: float | None, seconds: float | None, bold: bool = False) -> str:
    if mb is None:
        return "–"
    return _bold(f"{mb:,.0f} MB · {seconds:.2f} s", bold)


def headlines(outcomes: dict[str, Outcome]) -> str:
    """A few results, for the README."""
    lines = [
        "| | Polars `DataFrame` | Polars `LazyFrame` | Peregrine |",
        "|---|--:|--:|--:|",
    ]
    for name, text in HEADLINES.items():
        o = outcomes[name]
        cells = [
            _both(o.baseline_mb, o.baseline_s),
            _both(o.lazy_mb, o.lazy_s),
            _both(o.candidate_mb, o.candidate_s, bold=True),
        ]
        lines.append(f"| {text} | {' | '.join(cells)} |")
    return "\n".join(lines)


def tpch(outcomes: dict[str, Outcome]) -> str:
    """All queries of TPC-H together, for the README."""
    rows = [outcomes[name] for name in TPCH_QUERIES]
    ways = ("baseline", "lazy", "candidate", "candidate_lazy")
    peaks = {way: [getattr(o, f"{way}_mb") for o in rows] for way in ways}
    done = {way: [mb for mb in peaks[way] if not math.isnan(mb)] for way in ways}
    all_done = [o for o in rows if not any(math.isnan(getattr(o, f"{way}_mb")) for way in ways)]
    table = {
        "Queries that finish": [f"{len(done[way])} of {len(rows)}" for way in ways],
        "Largest peak memory": [f"{max(done[way]):,.0f} MB" for way in ways],
        "Median peak memory": [f"{statistics.median(done[way]):,.0f} MB" for way in ways],
        f"Time of the {len(all_done)} that finish everywhere": [
            f"{sum(getattr(o, f'{way}_s') for o in all_done):.1f} s" for way in ways
        ],
    }
    lines = [
        "| TPC-H | Polars `DataFrame` | Polars `LazyFrame` | Peregrine `DataFrame` "
        "| Peregrine `LazyFrame` |",
        "|---|--:|--:|--:|--:|",
        *(f"| {label} | {' | '.join(cells)} |" for label, cells in table.items()),
    ]
    return "\n".join(lines)


def replace(file: Path, name: str, text: str) -> None:
    start, end = f"<!-- {name}: start -->", f"<!-- {name}: end -->"
    before, rest = file.read_text().split(start)
    _, after = rest.split(end)
    file.write_text(f"{before}{start}\n\n{text}\n\n{end}{after}")


def main(reports: list[str]) -> None:
    outcomes = {}
    for report in reports:
        for o in json.loads(Path(report).read_text())["outcomes"]:
            outcomes[o["query"]] = Outcome(**o)
    replace(ROOT / "README.md", "headlines", headlines(outcomes))
    replace(ROOT / "py-polars" / "PYPI.md", "headlines", headlines(outcomes))
    replace(ROOT / "README.md", "tpch", tpch(outcomes))
    replace(ROOT / "docs" / "benchmarks.md", "results", results(outcomes))
    rows = [(HEADLINES[name], outcomes[name]) for name in PICTURE]
    (ROOT / "docs" / "benchmarks" / "overview.svg").write_text(chart.draw(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
