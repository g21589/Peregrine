"""Statistics of one group from their definitions, with exact arithmetic.

This shares no code with Polars, so it also finds errors that Polars and the candidate share.
"""

from __future__ import annotations

import math
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from typing import Any

EPSILON = 2.0**-52


class Exact:
    """A result with the error that a careful computation in `f64` can have."""

    def __init__(self, value: Any, error: float = 0.0) -> None:
        self.value = value
        self.error = error

    def matches(self, actual: Any, epsilon: float = EPSILON) -> bool:
        expected = self.value
        if isinstance(expected, Counter):
            return Counter("nan" if x != x else x for x in actual) == expected
        if expected is None or actual is None:
            return actual is expected
        if isinstance(expected, bool) or not isinstance(expected, (int, float, Fraction)):
            return bool(actual == expected)
        actual = float(actual)
        if isinstance(expected, float) and not math.isfinite(expected):
            return actual == expected or (math.isnan(actual) and math.isnan(expected))
        if not math.isfinite(actual):
            return False
        difference = abs(Fraction(actual) - Fraction(expected))
        return difference <= Fraction(epsilon) * (
            4 * abs(Fraction(expected)) + Fraction(self.error)
        )


def _root(x: Fraction, digits: int = 60) -> Fraction:
    scale = 10**digits
    return Fraction(math.isqrt(x.numerator * scale * scale // x.denominator), scale)


def _special_sum(values: list[Any]) -> float | None:
    """The sum if it is not finite."""
    special = {x for x in values if isinstance(x, float) and not math.isfinite(x)}
    if not special:
        return None
    return math.nan if len(special) > 1 or any(map(math.isnan, special)) else special.pop()


def _quantile(values: list[Any], q: float, how: str) -> Any:
    # NaN is larger than all other values.
    ordered = sorted(values, key=lambda x: (x != x, x))
    last = len(ordered) - 1
    # `q` stands for a decimal number, so 0.1 * 10 is exactly 1.
    position = Fraction(q * last)
    low, high = math.floor(position), math.ceil(position)
    match how:
        case "lower":
            return ordered[low]
        case "higher":
            return ordered[high]
        case "nearest":
            # Halves are rounded away from zero, after the product was rounded.
            return ordered[min(last, math.floor(q * last + 0.5))]
        case "equiprobable":
            return ordered[max(0, math.ceil(q * len(ordered)) - 1)]
    a, b = ordered[low], ordered[high]
    if any(isinstance(x, float) and not math.isfinite(x) for x in (a, b)):
        if low == high or a == b:
            return a
        return None if how == "linear" else (a + b) / 2
    a, b = Fraction(a), Fraction(b)
    return (a + b) / 2 if how == "midpoint" else a + (b - a) * (position - low)


def _ranks(values: list[Any]) -> list[Fraction]:
    ordered = sorted(values)
    first, count = {}, Counter(ordered)
    for i, x in enumerate(ordered):
        first.setdefault(x, i)
    return [first[x] + Fraction(count[x] + 1, 2) for x in values]


def _covariance(xs: list[Any], ys: list[Any]) -> tuple[Fraction, Fraction, Fraction, float]:
    """The sums of products of the deviations of x and y, x and x, and y and y."""
    xs, ys = [Fraction(x) for x in xs], [Fraction(y) for y in ys]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    xs_, ys_ = [x - mean_x for x in xs], [y - mean_y for y in ys]
    size = sum(abs(x * y) for x, y in zip(xs, ys, strict=True))
    return (
        sum((x * y for x, y in zip(xs_, ys_, strict=True)), Fraction(0)),
        sum((x * x for x in xs_), Fraction(0)),
        sum((y * y for y in ys_), Fraction(0)),
        size,
    )


def statistics(column: list[Any], weights: list[int]) -> dict[str, Exact]:
    """The statistics of `group_by_cases.STATISTICS` of a group.

    Leaves out those that the definitions do not settle, such as those with infinities.
    """
    pairs = [(x, w) for x, w in zip(column, weights, strict=True) if x is not None]
    values = [x for x, _ in pairs]
    n = len(values)
    output: dict[str, Exact] = {
        "count": Exact(n),
        "len": Exact(len(column)),
        "null_count": Exact(len(column) - n),
        "n_unique": Exact(len({"nan" if x != x else x for x in column})),
    }
    counts = Counter("nan" if x != x else x for x in column)
    output["mode"] = Exact(
        Counter(x for x, count in counts.items() if count == max(counts.values()))
    )
    is_float = any(isinstance(x, float) for x in values)
    special = _special_sum(values)
    size = sum(abs(Fraction(x)) for x in values if special is None)
    total: Any = special if special is not None else sum(map(Fraction, values), Fraction(0))
    output["sum"] = Exact(total, n * size if is_float else 0.0)

    if n == 0:
        output |= {name: Exact(None) for name in ("mean", "min", "max", "median", "arg_min")}
        output |= {f"std_{ddof}": Exact(None) for ddof in range(3)}
        output |= {f"var_{ddof}": Exact(None) for ddof in range(3)}
        return output
    output["mean"] = Exact(total if special is not None else total / n, size)

    numbers = [x for x in values if x == x]
    output["min"] = Exact(min(numbers, default=math.nan))
    output["max"] = Exact(max(numbers, default=math.nan))
    if numbers:
        output["arg_min"] = Exact(column.index(min(numbers)))
        output["arg_max"] = Exact(column.index(max(numbers)))

    for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0):
        for how in ("nearest", "higher", "lower", "midpoint", "linear", "equiprobable"):
            value = _quantile(values, q, how)
            if value is not None:
                largest = max((abs(x) for x in numbers if not math.isinf(x)), default=0)
                output[f"quantile_{q}_{how}"] = Exact(value, 8 * largest)
    output["median"] = output["quantile_0.5_midpoint"]

    if special is not None:
        return output

    exact = [Fraction(x) for x in values]
    mean = sum(exact, Fraction(0)) / n
    deviations = [x - mean for x in exact]
    squares = sum(x * x for x in exact)
    if squares > Fraction(10) ** 300:
        return output
    squares = float(squares)
    m2, m3, m4 = (sum(d**k for d in deviations) for k in (2, 3, 4))
    for ddof in range(3):
        if n <= ddof:
            output[f"var_{ddof}"] = output[f"std_{ddof}"] = Exact(None)
            continue
        variance = m2 / (n - ddof)
        error = 64 * squares / (n - ddof)
        output[f"var_{ddof}"] = Exact(variance, error)
        root = _root(variance)
        error = Fraction(EPSILON * error)
        smallest, largest = _root(max(Fraction(0), variance - error)), _root(variance + error)
        error = float(max(root - smallest, largest - root)) / EPSILON
        output[f"std_{ddof}"] = Exact(root, error)

    # What rounding does to the deviations, compared with their size.
    noise = squares / float(m2) if m2 else math.inf
    if m2 and noise < 1e6:
        skew = m3 / n / (m2 / n * _root(m2 / n))
        kurtosis = m4 * n / (m2 * m2)
        output["skew"] = Exact(skew, 64 * noise * (1 + abs(float(skew))))
        output["kurtosis"] = Exact(kurtosis - 3, 64 * noise * float(kurtosis))
        output["kurtosis_pearson"] = Exact(kurtosis, 64 * noise * float(kurtosis))
        if n > 2:
            factor = _root(Fraction(n * (n - 1))) / (n - 2)
            output["skew_unbiased"] = Exact(
                skew * factor, 64 * noise * (1 + abs(float(skew))) * float(factor)
            )
        if n > 3:
            unbiased = Fraction(n - 1, (n - 2) * (n - 3)) * ((n + 1) * kurtosis - 3 * (n - 1))
            error = 640 * noise * float(kurtosis)
            output["kurtosis_unbiased"] = Exact(unbiased, error)
            output["kurtosis_pearson_unbiased"] = Exact(unbiased + 3, error)

    if all(x > 0 for x in values):
        entropy = -math.fsum(float(x / total) * math.log(float(x / total)) for x in exact)
        output["entropy"] = Exact(entropy, (n + 64) * (math.log(n + 1) + 1))
        plain = -math.fsum(float(x) * math.log2(float(x)) for x in exact)
        size_ = math.fsum(abs(float(x) * math.log2(float(x))) for x in exact)
        output["entropy_2"] = Exact(plain, 64 * size_)
    product = math.prod(exact)
    if not is_float:
        output["product"] = Exact(product)
    elif abs(product) < Fraction(10) ** 300 and (
        not product or abs(product) > Fraction(1, 10**290)
    ):
        output["product"] = Exact(product, n * float(abs(product)))

    ws = [w for _, w in pairs]
    sxy, sxx, syy, size_xy = _covariance(values, ws)
    if n > 1:
        output["cov"] = Exact(sxy / (n - 1), 16 * float(size_xy) / (n - 1))
        if sxx and syy and noise < 1e6:
            correlation = sxy / _root(sxx * syy)
            output["corr"] = Exact(correlation, 256 * noise)
            rxy, rxx, ryy, _ = _covariance(_ranks(values), _ranks(ws))
            output["spearman"] = Exact(rxy / _root(rxx * ryy), 256 * n)
    weighted = sum(x * w for x, w in zip(exact, ws, strict=True)) / sum(ws)
    output["weighted_mean"] = Exact(
        weighted, 8 * float(sum(abs(x) * w for x, w in zip(exact, ws, strict=True))) / sum(ws)
    )
    return output


def to_number(value: Any) -> Any:
    if isinstance(value, list):
        return [to_number(x) for x in value]
    if isinstance(value, bool):
        return int(value)
    return Fraction(value) if isinstance(value, Decimal) else value
