"""Small helpers the archive scripts share: atomic file writes, requests
with retries (and the Retry-After header), and the exit rule for a run with
failures.

Importing this module needs only the standard library (requests is
imported where it is used): scripts/refresh_all.py imports it, and must
start and report even when the environment's packages cannot be loaded.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import os
import time
from collections.abc import Callable, Container, Iterable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

USER_AGENT = "research-client/1.0"  # the plain client name every request sends
# Wikimedia asks clients to name a contact in the User-Agent (and limits the
# ones that don't more tightly); the project's page is the contact. The
# string ends with requests' version, so WIKIMEDIA_USER_AGENT is built on
# first use (module __getattr__ below), keeping this module's import free
# of requests.
WIKIMEDIA_CONTACT = (
    "nbaPredicts-research/1.0 (https://github.com/martinez-hub/nbaPredicts)"
)
MAX_WAIT = 600.0  # seconds: the longest retry_after asks a caller to wait
RETRY = (429, 500, 502, 503, 504)  # statuses that mean "wait and ask again"

log = logging.getLogger(__name__)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write data to path so that a reader, or the next run after a kill,
    sees either the old file or the whole new one: the bytes go to a temporary
    file in the same directory (os.replace is atomic only within one file
    system), are synced, and the temporary file is renamed over path."""
    path = Path(path)
    # One temp name per target: a temp left by a killed run is overwritten
    # by the next write instead of piling up.
    tmp = path.with_name(f".{path.name}.tmp")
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


def write_gzip(path: Path, text: str) -> None:
    """text, encoded as UTF-8 and gzipped, written by atomic_write_bytes;
    the folder is made if needed. The gzip header names the file without
    its .gz, as gzip.open(path) writes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(path.name, "wb", fileobj=buf) as f:
        f.write(text.encode("utf-8"))
    atomic_write_bytes(path, buf.getvalue())


def write_json_gz(path: Path, obj: object, **dumps: Any) -> None:
    """obj as gzipped JSON, ``json.dumps(obj, **dumps)``, by write_gzip."""
    write_gzip(path, json.dumps(obj, **dumps))


def write_csv_gz(path: Path, fields: list[str], rows: Iterable[dict]) -> None:
    """rows as a gzipped CSV with a header line and csv's CRLF line ends,
    by write_gzip."""
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    write_gzip(path, text.getvalue())


def retry_after(
    resp, default: float, pad: float = 0.0, max_wait: float | None = MAX_WAIT
) -> float:
    """Seconds to wait before retrying, from the response's Retry-After header.

    The header is either delta-seconds ("120") or an HTTP-date ("Wed, 21 Oct
    2026 07:28:00 GMT"); ``pad`` seconds are added to the wait it gives. A
    missing or unreadable value, or a wait of zero or less (a date already
    past), gives ``default``: retrying at once would spend the caller's tries
    in a burst. The result is capped at ``max_wait`` (None: no cap), so one
    answer cannot hold a run past its time limit.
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
        wait = (when - datetime.now(UTC)).total_seconds() if when else math.nan
    wait += pad
    if not math.isfinite(wait) or wait <= 0:
        wait = float(default)
    return wait if max_wait is None else min(wait, max_wait)


class Refused(RuntimeError):
    """The server refused the client; the run stops instead of working
    around it."""


class GaveUp(RuntimeError):
    """No usable answer after every try."""


class AllBut:
    """Every HTTP status except the given ones (a ``retry`` for fetch that
    asks again on any other answer)."""

    def __init__(self, *statuses: int) -> None:
        self.statuses = statuses

    def __contains__(self, status: object) -> bool:
        return status not in self.statuses


def fetch(
    session,
    url: str,
    *,
    tries: int,
    method: str = "GET",
    pause: float = 0.0,
    wait: float = 10.0,
    error_wait: float | None = None,
    pad: float = 0.0,
    max_wait: float | None = MAX_WAIT,
    refuse: Container[int] = (401, 403),
    retry: Container[int] = RETRY,
    parse: Callable[[Any], Any] | None = None,
    timeout: float = 60,
    **kwargs,
):
    """One request, tried up to ``tries`` times; returns the response, or
    ``parse(response)`` when parse is given.

    Each try sleeps ``pause`` seconds first, then sends
    ``session.request(method, url, timeout=timeout, **kwargs)``:

    - no answer (a requests exception): wait ``error_wait`` (default
      ``wait``) seconds times the try number, and try again;
    - a status in ``refuse``: raise Refused, without another request;
    - a status in ``retry``: wait ``retry_after(response, wait x try number,
      pad, max_wait)`` and try again;
    - any other status: return the response (raise_for_status is the
      caller's), or parse(response). A JSON decode error from parse means
      the answer was cut off: wait as for no answer and try again. Other
      errors from parse propagate.

    The last try waits like the others before GaveUp is raised.
    """
    import requests

    if error_wait is None:
        error_wait = wait
    for attempt in range(tries):
        if pause:
            time.sleep(pause)
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as err:
            log.warning("%s: %s (try %d)", url, err, attempt + 1)
            time.sleep(error_wait * (attempt + 1))
            continue
        status = resp.status_code
        if status in refuse:
            raise Refused(f"{status} from {resp.url}")
        if status in retry:
            seconds = retry_after(resp, wait * (attempt + 1), pad, max_wait)
            log.warning(
                "%s: %d, waiting %.0f s (try %d)", url, status, seconds, attempt + 1
            )
            time.sleep(seconds)
            continue
        if parse is None:
            return resp
        try:
            return parse(resp)
        except (json.JSONDecodeError, requests.JSONDecodeError) as err:
            log.warning("%s: answer cut off (%s) (try %d)", url, err, attempt + 1)
            time.sleep(error_wait * (attempt + 1))
    raise GaveUp(f"{url}: no usable answer in {tries} tries")


class Streak:
    """Failures in a row: failed() counts one and says whether ``limit``
    are reached (the run should stop); ok() starts the count again."""

    def __init__(self, limit: int) -> None:
        self.limit, self.count = limit, 0

    def failed(self) -> bool:
        self.count += 1
        return self.count >= self.limit

    def ok(self) -> None:
        self.count = 0


def __getattr__(name: str) -> str:
    if name == "WIKIMEDIA_USER_AGENT":
        import requests

        return f"{WIKIMEDIA_CONTACT} python-requests/{requests.__version__}"
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_failed(saved: int, failed: int) -> bool:
    """Whether a run should exit non-zero so the daily refresh reports it:
    something failed and nothing was saved, or more failed than were saved.
    A run with nothing to fetch (0, 0) is not a failure."""
    return failed > 0 and (saved == 0 or failed > saved)
