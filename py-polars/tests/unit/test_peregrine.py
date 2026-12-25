from __future__ import annotations

import pickle
import subprocess
import sys

import polars as pl


def _run(code: str) -> str:
    return subprocess.check_output([sys.executable, "-c", code], text=True).strip()


def test_peregrine_is_polars() -> None:
    import peregrine

    assert peregrine is pl
    assert peregrine.DataFrame({"a": [1]}).equals(pl.DataFrame({"a": [1]}))


def test_peregrine_submodules_are_shared() -> None:
    import peregrine.selectors as cs
    from peregrine.exceptions import ColumnNotFoundError
    from peregrine.testing import assert_frame_equal

    import polars.exceptions
    import polars.selectors
    import polars.testing

    assert cs is polars.selectors
    assert ColumnNotFoundError is polars.exceptions.ColumnNotFoundError
    assert assert_frame_equal is polars.testing.assert_frame_equal
    assert polars.testing.__spec__ is not None
    assert polars.testing.__spec__.name == "polars.testing"


def test_peregrine_first_import() -> None:
    out = _run(
        "from peregrine.testing import assert_frame_equal\n"
        "import peregrine as pl, polars\n"
        "print(pl is polars, 'peregrine.testing' in __import__('sys').modules)"
    )
    assert out == "True True"


def test_peregrine_missing_submodule() -> None:
    out = _run(
        "try:\n    import peregrine.nope\n"
        "except ModuleNotFoundError as e:\n    print(e.name)"
    )
    assert out == "polars.nope"


def test_peregrine_pickle_loads_without_alias() -> None:
    import peregrine

    data = pickle.dumps(peregrine.DataFrame({"a": [1, 2]}))
    assert b"peregrine" not in data
    out = _run(f"import pickle; print(pickle.loads({data!r})['a'].sum())")
    assert out == "3"
