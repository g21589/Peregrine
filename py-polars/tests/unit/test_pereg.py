from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

import pereg as pl


def _run(code: str, *args: str, **env: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", **env},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


# Stands in for an installed Polars.
BLOCK_POLARS = """\
import sys
class Block:
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] in ("polars", "_polars_runtime_32"):
            raise AssertionError(f"imported {name}")
sys.meta_path.insert(0, Block())
"""


def test_does_not_depend_on_polars() -> None:
    requirements = importlib.metadata.requires("pereg") or []
    assert not [r for r in requirements if "extra ==" not in r]
    names = {re.split(r"[^\w-]", r)[0] for r in requirements}
    assert "polars" not in names

    files = importlib.metadata.files("pereg") or []
    assert not [f for f in files if f.parts[0].startswith(("polars", "_polars"))]


def test_does_not_import_polars() -> None:
    out = _run(
        BLOCK_POLARS
        + """\
import pkgutil, importlib
import pereg as pl
for module in pkgutil.walk_packages(pl.__path__, "pereg."):
    if module.name != "pereg.as_polars":
        try:
            importlib.import_module(module.name)
        except ImportError as error:  # Of an optional package that is not installed.
            assert "require" in str(error).lower(), module.name
df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
df.lazy().select(pl.col("a").map_elements(lambda x: x + 1, pl.Int64)).collect()
print([name for name in sys.modules if name.partition(".")[0] == "polars"])
"""
    )
    assert out == "[]"


def test_sources_do_not_import_polars() -> None:
    pattern = re.compile(
        r"""^\s*(import|from) polars\b|["']polars\.(?!io_plugin|sink-uuid)""",
        re.MULTILINE,
    )
    for path in Path(pl.__file__).parent.rglob("*.py"):
        if path.name not in ("as_polars.py", "profiles.py"):
            match = pattern.search(path.read_text(encoding="utf-8"))
            assert match is None, (path, match)


def test_config_does_not_affect_polars() -> None:
    out = _run(
        """\
import os
before = dict(os.environ)
import pereg as pl
assert dict(os.environ) == before
pl.Config.set_tbl_rows(3)
pl.Config.set_verbose(False)
print({k: v for k, v in os.environ.items() if before.get(k) != v})
print(pl.Series(range(9)))
pl.Config.restore_defaults()
assert dict(os.environ) == before
"""
    )
    changes, _, table = out.partition("\n")
    assert changes == "{'PEREG_FMT_MAX_ROWS': '3', 'PEREG_VERBOSE': '0'}"
    assert table.count("\n") == 7


def test_config_variables_of_polars() -> None:
    code = """\
import pereg as pl
print(pl.Config.state(if_set=True)["POLARS_FMT_MAX_ROWS"], str(pl.Series(range(99))).count("\\n"))
pl.Config.set_tbl_rows(None)
print(pl.Config.state()["POLARS_FMT_MAX_ROWS"], str(pl.Series(range(99))).count("\\n"))
import os
print(os.environ["POLARS_FMT_MAX_ROWS"])
"""
    out = _run(code, POLARS_FMT_MAX_ROWS="3")
    assert out.split("\n") == ["3 7", "None 14", "3"]
    out = _run(code, POLARS_FMT_MAX_ROWS="3", PEREG_FMT_MAX_ROWS="5")
    assert out.split("\n")[0] == "5 9"


def test_packages_that_know_polars(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", None], "c": [0.5, None, 1.5]})
    if importlib.util.find_spec("altair"):
        chart = df.plot.scatter(x="a", y="c", color="b").to_dict()
        assert chart["encoding"]["color"]["type"] == "nominal"
        assert df["c"].plot.hist().to_dict()["mark"]["type"] == "bar"
    if importlib.util.find_spec("great_tables"):
        html = df.style.fmt_number("c", decimals=2).as_raw_html()
        assert ">0.50</td>" in html
    if importlib.util.find_spec("fastexcel") and importlib.util.find_spec("xlsxwriter"):
        path = tmp_path / "table.xlsx"
        df.write_excel(path, table_name="numbers")
        out = pl.read_excel(path, table_name="numbers")
        assert type(out) is pl.DataFrame
        assert out.equals(df)


def test_version() -> None:
    out = _run(
        """\
import importlib.metadata
import pereg as pl
assert pl.__version__ == pl.build_info()["version"] == importlib.metadata.version("pereg")
pl.show_versions()
import pereg.as_polars
import polars
assert polars.__version__ == polars.build_info()["version"] == polars.__polars_version__
print(polars.__version__)
"""
    )
    assert re.search(rf"^Peregrine: +{re.escape(pl.__version__)}$", out, re.MULTILINE)
    assert re.search(
        rf"^Polars: +{re.escape(pl.__polars_version__)}$", out, re.MULTILINE
    )
    assert out.endswith(f"\n{pl.__polars_version__}")


def test_as_polars() -> None:
    out = _run(
        """\
import pereg as pl
import pereg.as_polars
import polars, polars.selectors as cs
from polars.exceptions import ColumnNotFoundError
from polars.testing import assert_frame_equal
import pereg.testing
assert polars is pl
assert cs is pl.selectors
assert ColumnNotFoundError is pl.exceptions.ColumnNotFoundError
assert assert_frame_equal is pl.testing.assert_frame_equal
assert pl.testing.__spec__.name == "pereg.testing"
try:
    import polars.nope
except ModuleNotFoundError as e:
    print(e.name)
"""
    )
    assert out == "pereg.nope"


def test_scan_database(tmp_path: Path) -> None:
    pytest.importorskip("polars_database")
    path = tmp_path / "data.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE t (a INTEGER)")
        connection.execute("INSERT INTO t VALUES (1), (NULL)")
        connection.commit()
    out = _run(
        """\
import sys
import pereg as pl
df = pl.scan_database("SELECT * FROM t", "sqlite:///" + sys.argv[1]).collect()
assert type(df) is pl.DataFrame
print(df.rows())
""",
        str(path),
    )
    assert out == "[(1,), (None,)]"


def test_as_polars_in_duckdb() -> None:
    pytest.importorskip("duckdb")
    out = _run(
        """\
import pickle
import pereg as pl
import pereg.as_polars
import duckdb
frame = pl.LazyFrame({"a": [1, None, 3]})
df = duckdb.sql("SELECT a FROM frame WHERE a > 1").pl()
assert type(df) is pl.DataFrame
assert b"polars" not in pickle.dumps(df)
print(df.rows())
"""
    )
    assert out == "[(3,)]"


def test_as_polars_in_narwhals() -> None:
    # It refuses old versions of Polars. Altair, Plotly and scikit-learn use it.
    pytest.importorskip("narwhals")
    out = _run(
        """\
import pereg.as_polars
import narwhals as nw
import polars as pl
df = nw.from_native(pl.DataFrame({"a": [1, None, 3]}))
print(df.select(nw.col("a").sum()).to_native().rows())
"""
    )
    assert out == "[(4,)]"


@pytest.mark.skipif(
    importlib.util.find_spec("polars") is None, reason="Polars is not installed"
)
@pytest.mark.parametrize("order", [("polars", "pereg"), ("pereg", "polars")])
def test_next_to_polars(order: tuple[str, str]) -> None:
    out = _run(
        """\
import os, pickle, sys
from importlib import import_module
for name in sys.argv[1:]:
    import_module(name)
import pereg as pg, polars as pl

assert pg.DataFrame is not pl.DataFrame
assert pl.DataFrame.__module__ == "polars.dataframe.frame"
assert pg.DataFrame.__module__ == "pereg.dataframe.frame"
assert not issubclass(pg.exceptions.ComputeError, pl.exceptions.PolarsError)

data = {"a": [3, 1, 2, None], "b": ["x", "y", None, "x"], "c": [[1], [], None, [2, 3]]}
frames = [m.DataFrame(data) for m in (pg, pl)]
results = [
    df.group_by("b", maintain_order=True).agg(m.col("a").sum(), m.col("c").first()).sort("b")
    for m, df in zip((pg, pl), frames)
]
assert str(results[0]) == str(results[1])
assert results[0].rows() == results[1].rows()

# Data can go from one to the other.
assert pg.DataFrame(frames[1]).equals(frames[0])
assert pl.DataFrame(frames[0]).equals(frames[1])
assert pg.Series(frames[1]["c"]).equals(frames[0]["c"])
assert pl.Series(frames[0]["c"]).equals(frames[1]["c"])
for m, df in zip((pg, pl), frames):
    assert type(pickle.loads(pickle.dumps(df))) is m.DataFrame

# Options and settings apply to only one of them.
pg.Config.set_tbl_rows(1)
pg.Config.set_fmt_float("full")
assert "POLARS_FMT_MAX_ROWS" not in os.environ
assert str(frames[0]) != str(frames[1]) == str(pl.DataFrame(data))
try:
    import pereg.as_polars
except ImportError as e:
    print(str(e).split(".")[0])
""",
        *order,
    )
    assert out == "Polars has already been imported"
