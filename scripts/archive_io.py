"""Small helpers the archive scripts share: atomic file writes and the
Retry-After header."""

from __future__ import annotations

import math
import os
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path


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
    2026 07:28:00 GMT"); a date already past means retry now (0). A missing,
    negative or unreadable value gives ``default``.
    """
    value = (resp.headers.get("Retry-After") or "").strip()
    if not value:
        return float(default)
    try:
        wait = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError, OverflowError):
            return float(default)
        if when.tzinfo is None:  # "-0000": UTC, the zone HTTP-dates use
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    if not math.isfinite(wait) or wait < 0:
        return float(default)
    return wait
