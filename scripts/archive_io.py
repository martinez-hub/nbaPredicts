"""Small helpers the archive scripts share: atomic file writes, the
Retry-After header, and the exit rule for a run with failures."""

from __future__ import annotations

import math
import os
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

MAX_WAIT = 600.0  # seconds: the longest retry_after asks a caller to wait


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write data to path so that a reader, or the next run after a kill,
    sees either the old file or the whole new one: the bytes go to a temporary
    file in the same directory (os.replace is atomic only within one file
    system), are synced, and the temporary file is renamed over path."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """atomic_write_bytes for text, encoded as UTF-8."""
    atomic_write_bytes(path, text.encode("utf-8"))


def retry_after(resp, default: float) -> float:
    """Seconds to wait before retrying, from the response's Retry-After header.

    The header is either delta-seconds ("120") or an HTTP-date ("Wed, 21 Oct
    2026 07:28:00 GMT"). A missing or unreadable value, or a wait of zero or
    less (a date already past), gives ``default``: retrying at once would
    spend the caller's tries in a burst. Every result is capped at MAX_WAIT,
    so one answer cannot hold a run past its time limit.
    """
    value = (resp.headers.get("Retry-After") or "").strip()
    try:
        wait = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError, OverflowError):
            when = None
        if when is not None and when.tzinfo is None:  # "-0000": UTC
            when = when.replace(tzinfo=UTC)
        wait = (when - datetime.now(UTC)).total_seconds() if when else 0.0
    if not math.isfinite(wait) or wait <= 0:
        wait = float(default)
    return min(wait, MAX_WAIT)


def run_failed(saved: int, failed: int) -> bool:
    """Whether a run should exit non-zero so the daily refresh reports it:
    something failed and nothing was saved, or more failed than were saved.
    A run with nothing to fetch (0, 0) is not a failure."""
    return failed > 0 and (saved == 0 or failed > saved)
