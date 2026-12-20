"""Copy every version of the official injury report PDF, kept local.

The league republished its injury report three times a day, then hourly from
2021-10, then every 15 minutes from 2025-12-21, and the CDN still serves the
old files under their old names. sportsdataverse's parsed copy lists every
version's time (``report_datetime``), so only those names are requested:
``Injury-Report_2024-01-15_05PM.pdf`` before the 15-minute switch (versions
stamped hh:30 are named for the hour) and ``..._05_30PM.pdf`` after it. NBA
data: it stays in data_local/.

    uv run python scripts/injury_pdf_archive.py

The CDN answers a missing file with 403 (or 404), and those versions are
recorded as missing. 403 is also its refusal, so a 403 counts as "missing"
only when the CDN still serves a file: a later version in the same run, or,
for the 403s after the last file saved, a file the archive already has (in
its own folder or the daily copies). Any other failure (a 5xx, a 429, a page
that is not a PDF, no answer) is transient and left for the next run; 25 of
them with no file saved in between stop the run (exit 2), and the 403s since
the last file saved are then not recorded. The run exits 1 when failures
outnumber the files saved, or when something failed and nothing was saved.
"""

from __future__ import annotations

import glob
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_bytes, atomic_write_text, run_failed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data_local" / "sportsdataverse" / "nba_stats_injury_report"
OUT = ROOT / "data_local" / "injury_pdfs"
CACHED = ROOT / "cache.nosync" / "injury_reports"  # the archive's daily copies
URL = "https://ak-static.cms.nba.com/referee/injury/{name}"
SWITCH = pd.Timestamp("2025-12-21")  # 15-minute names from here on
USER_AGENT = "research-client/1.0"
PAUSE = 1.0
STREAK = 25  # transient failures with no file saved between them: stop

log = logging.getLogger("injury_pdf_archive")


def file_name(ts: pd.Timestamp) -> str | None:
    if ts >= SWITCH:
        if ts.minute not in (0, 15, 30, 45):
            return None
        return f"Injury-Report_{ts:%Y-%m-%d_%I_%M%p}.pdf"
    if ts.minute != 30:
        return None
    return f"Injury-Report_{ts:%Y-%m-%d_%I%p}.pdf"


def still_served(session: requests.Session) -> bool:
    """Whether the CDN serves a file this archive already has."""
    pattern = "Injury-Report_*.pdf"
    have = sorted([*OUT.glob(pattern), *CACHED.glob(pattern)], key=lambda p: p.name)
    if not have:
        return False
    time.sleep(PAUSE)
    try:
        resp = session.get(URL.format(name=have[-1].name), timeout=60)
    except requests.RequestException:
        return False
    return resp.status_code == 200 and resp.content[:4] == b"%PDF"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    files = sorted(glob.glob(str(RELEASE / "injury_report_*.parquet")))
    stamps = pd.concat(pd.read_parquet(f, columns=["report_datetime"]) for f in files)
    names = sorted(
        {n for n in map(file_name, stamps["report_datetime"].drop_duplicates()) if n}
    )
    OUT.mkdir(parents=True, exist_ok=True)
    missing_path = OUT / "missing.json"
    missing = (
        set(json.loads(missing_path.read_text())) if missing_path.exists() else set()
    )
    todo = [
        n
        for n in names
        if n not in missing and not (OUT / n).exists() and not (CACHED / n).exists()
    ]
    log.info("%d versions listed; %d to fetch", len(names), len(todo))
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    got = failed = transient = 0
    since_saved: list[str] = []  # 403/404 names since the last file saved
    for i, name in enumerate(todo):
        time.sleep(PAUSE)
        resp = None
        for attempt in range(4):  # the CDN drops a connection now and then
            try:
                resp = session.get(URL.format(name=name), timeout=60)
                break
            except requests.RequestException as err:
                log.warning("%s: %s (retry %d)", name, err, attempt + 1)
                time.sleep(30 * (attempt + 1))
        status = resp.status_code if resp is not None else "no answer"
        if status == 200 and resp.content[:4] == b"%PDF":
            atomic_write_bytes(OUT / name, resp.content)
            got += 1
            since_saved, transient = [], 0
        elif status in (403, 404):
            missing.add(name)
            since_saved.append(name)
        else:
            failed += 1  # not marked missing: a later run tries again
            transient += 1
            log.warning("%s: %s; tried again next run", name, status)
            if transient >= STREAK:
                kept = missing - set(since_saved)
                atomic_write_text(missing_path, json.dumps(sorted(kept)))
                log.error(
                    "%d transient failures since the last file saved (last: %s): "
                    "stopping",
                    transient,
                    status,
                )
                sys.exit(2)
        if (i + 1) % 500 == 0:
            kept = missing - set(since_saved)
            atomic_write_text(missing_path, json.dumps(sorted(kept)))
            log.info(
                "%d of %d: %d saved, %d missing", i + 1, len(todo), got, len(missing)
            )
    unconfirmed = since_saved
    if unconfirmed and not still_served(session):
        log.warning(
            "%d versions answered 403/404 after the last file saved, and a saved "
            "file is not served either: not recorded",
            len(unconfirmed),
        )
        missing -= set(unconfirmed)
        failed += len(unconfirmed)
    atomic_write_text(missing_path, json.dumps(sorted(missing)))
    log.info(
        "saved %d; %d failed (tried again next run); "
        "%d listed versions missing on the CDN",
        got,
        failed,
        len(missing),
    )
    if run_failed(got, failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
