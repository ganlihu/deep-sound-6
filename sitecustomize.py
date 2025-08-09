
"""
sitecustomize.py
Automatically imported by the Python interpreter on startup.

Functions
---------
1. Force stdout / stderr to UTF-8 so non-ASCII characters don’t become �.
2. Optionally switch process locale to a UTF-8 variant.
3. Enable colored, more informative tracebacks when `better-exceptions`
   is available (non-mandatory dependency).
"""
from __future__ import annotations

import io
import locale
import os
import sys

# ----------------------------------------------------------------------
# 1. Force UTF-8 for stdout / stderr
# ----------------------------------------------------------------------
def _set_utf8_stream(text_io: io.TextIOWrapper) -> io.TextIOWrapper:
    """
    Re-wrap a TextIO object with UTF-8 encoding (Python < 3.7 fallback).
    """
    return io.TextIOWrapper(
        buffer=text_io.buffer,
        encoding="utf-8",
        errors="replace",
        newline="\n",
        line_buffering=True,
    )


try:
    # Python ≥ 3.7
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    # Older Python — rebuild wrappers
    sys.stdout = _set_utf8_stream(sys.stdout)
    sys.stderr = _set_utf8_stream(sys.stderr)

# ----------------------------------------------------------------------
# 2. Try switching locale to a UTF-8 variant
# ----------------------------------------------------------------------
for loc in ("C.UTF-8", "en_US.UTF-8", "zh_CN.UTF-8"):
    try:
        locale.setlocale(locale.LC_ALL, loc)
        break
    except locale.Error:
        continue

# Also force environment so subprocesses inherit it
os.environ.setdefault("LC_ALL", "C.UTF-8")
os.environ.setdefault("LANG", "C.UTF-8")

# ----------------------------------------------------------------------
# 3. Pretty tracebacks via better-exceptions (optional)
# ----------------------------------------------------------------------
try:
    import better_exceptions

    better_exceptions.hook()  # type: ignore[attr-defined]
except ImportError:
    # No hard dependency — just skip
    pass
