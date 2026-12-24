"""Safe use of IDs in request paths.

IDs reach the adapters from outside the process: an MCP client passes them as
tool arguments, and trace IDs are chosen by the instrumented app. Interpolated
raw, `../../../other-org/other-repo/issues/1` addresses a different resource
with the adapter's own credentials.
"""

import re
from urllib.parse import quote

from docket.errors import DocketError


def path_segment(value: str, *, what: str, error_cls: type[DocketError]) -> str:
    """Escape a free-form ID so it stays one path segment."""
    if value in ("", ".", ".."):
        raise error_cls(f"Invalid {what}: {value!r}")
    return quote(value, safe="")


def checked_id(
    value: str, pattern: re.Pattern[str], *, what: str, error_cls: type[DocketError]
) -> str:
    """Return `value` if all of it matches `pattern`, for IDs with a known format."""
    if not pattern.fullmatch(value):
        raise error_cls(f"Invalid {what}: {value!r}")
    return value
