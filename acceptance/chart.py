"""Draw the picture of a few results for the README."""

from __future__ import annotations

from html import escape

from acceptance.bench import Outcome

WIDTH, BAR, GAP, BETWEEN = 960, 14, 2, 24
TOP, LABELS = 148, 32
# Where each of the two charts starts, and how long its longest bar is.
PANELS = (
    ("Peak memory, MB", "mb", 262, 260, "{:,.0f}"),
    ("Time, seconds", "s", 622, 250, "{:.2f}"),
)
SERIES = (
    ("Polars DataFrame", "baseline", "first"),
    ("Polars LazyFrame", "lazy", "second"),
    ("Peregrine", "candidate", "ours"),
)

STYLE = """\
text { font-family: Arial, Helvetica, "Liberation Sans", sans-serif; font-size: 14px; fill: #191919; }
.title { font-size: 21px; font-weight: bold; }
.head { font-weight: bold; }
.mut { fill: #5c5c5c; }
.small { font-size: 12px; }
.page { fill: #ffffff; stroke: #d5d5d5; }
.base { stroke: #b4b4b4; }
.first { fill: #7d7d7d; }
.second { fill: #bdbdbd; }
.ours { fill: #257de0; }
@media (prefers-color-scheme: dark) {
  text { fill: #efefef; }
  .mut { fill: #a8a8a8; }
  .page { fill: #191919; stroke: #3a3a3a; }
  .base { stroke: #686868; }
  .first { fill: #a6a6a6; }
  .second { fill: #5f5f5f; }
  .ours { fill: #338ced; }
}"""


def _bar(x: float, y: float, width: float, style: str) -> str:
    """Round at the end, and square where it starts."""
    r = min(4, width)
    return (
        f'<path d="M{x} {y}h{width - r:.1f}a{r:.1f} 4 0 0 1 {r:.1f} 4v{BAR - 8}'
        f'a{r:.1f} 4 0 0 1 -{r:.1f} 4h-{width - r:.1f}z" class="{style}"/>'
    )


def draw(rows: list[tuple[str, Outcome]]) -> str:
    group = len(SERIES) * (BAR + GAP) - GAP
    height = TOP + len(rows) * (group + BETWEEN) + 8
    text = "; ".join(
        f"{label}: "
        + ", ".join(
            f"{name} {getattr(o, f'{way}_mb'):,.0f} MB and {getattr(o, f'{way}_s'):.2f} s"
            for name, way, _ in SERIES
        )
        for label, o in rows
    )
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
        f'height="{height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Memory and time of Polars and Peregrine</title>',
        f'<desc id="desc">{escape(text)}.</desc>',
        f"<style>\n{STYLE}\n</style>",
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="10" class="page"/>',
        f'<text x="{LABELS}" y="44" class="title">Common operations with Polars and with Peregrine</text>',
        f'<text x="{LABELS}" y="67" class="mut">A Parquet file with 20 million rows and 8 columns, '
        "on 4 cores. Shorter is better.</text>",
    ]
    x = LABELS
    for name, _, style in SERIES:
        lines.append(f'<rect x="{x}" y="87" width="12" height="12" rx="2" class="{style}"/>')
        lines.append(f'<text x="{x + 19}" y="98">{name}</text>')
        x += 160
    for head, unit, left, longest, form in PANELS:
        lines.append(f'<text x="{left}" y="{TOP - 16}" class="head">{head}</text>')
        most = max(getattr(o, f"{way}_{unit}") for _, o in rows for _, way, _ in SERIES)
        for i, (_, o) in enumerate(rows):
            for j, (_, way, style) in enumerate(SERIES):
                value = getattr(o, f"{way}_{unit}")
                y = TOP + i * (group + BETWEEN) + j * (BAR + GAP)
                width = value / most * longest
                lines.append(_bar(left, y, width, style))
                bold = "head" if way == "candidate" else "mut"
                lines.append(
                    f'<text x="{left + width + 6:.1f}" y="{y + 11}" class="{bold} small">'
                    f"{form.format(value)}</text>"
                )
        bottom = TOP + len(rows) * (group + BETWEEN) - BETWEEN
        lines.append(f'<path d="M{left - 0.5} {TOP - 4}V{bottom + 4}" class="base"/>')
    for i, (label, _) in enumerate(rows):
        y = TOP + i * (group + BETWEEN) + group / 2 + 5
        lines.append(f'<text x="{LABELS}" y="{y:.0f}">{escape(label)}</text>')
    return "\n".join([*lines, "</svg>"]) + "\n"
