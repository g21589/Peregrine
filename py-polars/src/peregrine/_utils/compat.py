"""Parts of the standard library that Python 3.10 does not have."""

from __future__ import annotations

import datetime
import sys

UTC = datetime.timezone.utc  # noqa: UP017


def add_note(error: BaseException, note: str) -> None:
    """Add a note to an exception, as `BaseException.add_note` does."""
    if sys.version_info >= (3, 11):  # noqa: UP036
        error.add_note(note)
        return
    # Tracebacks do not show notes, so it becomes a part of the message.
    error.__notes__ = [*getattr(error, "__notes__", []), note]
    if error.args and isinstance(error.args[0], str):
        error.args = (f"{error.args[0]}\n{note}", *error.args[1:])
