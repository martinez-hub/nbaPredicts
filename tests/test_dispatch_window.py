"""The launchd dispatcher's window (scripts/launchd/nbapredicts-dispatch.sh).

Sourcing the script defines its functions without calling GitHub. The tests
run ``window_start`` with /bin/bash, which is bash 3.2 on macOS, the shell
launchd starts the script with.
"""

from __future__ import annotations

import re
import subprocess
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "launchd" / "nbapredicts-dispatch.sh"
DAILY = ROOT / ".github" / "workflows" / "daily.yml"
EASTERN = ZoneInfo("America/New_York")
# The launchd slots in com.martinez-hub.nbapredicts-dispatch.plist, local time.
LAUNCHD = (time(6, 45), time(17, 50), time(19, 15))


def sourced(command: str, *args: str) -> str:
    """Output of ``command`` in a /bin/bash that has sourced the script;
    ``args`` are its positional parameters."""
    out = subprocess.run(
        ["/bin/bash", "-c", f'. "$1"; shift; {command}', "_", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return out.stdout


def window_starts(*nows: datetime) -> list[datetime]:
    epochs = [str(int(now.timestamp())) for now in nows]
    out = sourced('for t in "$@"; do window_start "$t"; done', *epochs)
    return [datetime.fromtimestamp(int(s), UTC) for s in out.split()]


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def eastern(day: date, at: time) -> datetime:
    return datetime.combine(day, at, tzinfo=EASTERN)


def daily_slots() -> list[int]:
    """daily.yml's cron slots, in minutes after 00:00 UTC."""
    crons = re.findall(r'cron: "(\d+) (\d+) \* \* \*"', DAILY.read_text())
    return sorted(int(h) * 60 + int(m) for m, h in crons)


def test_slots_match_daily_yml():
    assert daily_slots() == [int(s) for s in sourced('echo "$SLOTS"').split()]


def loaded_slots(path: Path) -> list[int]:
    return [
        int(s) for s in sourced('load_slots "$1"; echo "$SLOTS"', str(path)).split()
    ]


def test_load_slots_reads_the_crons(tmp_path):
    daily = tmp_path / "daily.yml"
    daily.write_text(
        "on:\n"
        "  schedule:\n"
        '    - cron: "30 14 * * *" # afternoon\n'
        '    - cron: "07 09 * * *"\n'
        '    - cron: "0 */6 * * *" # not a daily slot\n'
        '    - cron: "0 22 * * *"\n'
    )
    assert loaded_slots(daily) == [9 * 60 + 7, 14 * 60 + 30, 22 * 60]
    assert loaded_slots(DAILY) == daily_slots()


def test_load_slots_falls_back_to_the_built_in_list(tmp_path):
    built_in = daily_slots()
    assert loaded_slots(tmp_path / "missing.yml") == built_in
    (tmp_path / "empty.yml").write_text("on:\n  workflow_dispatch:\n")
    assert loaded_slots(tmp_path / "empty.yml") == built_in


@pytest.mark.parametrize(
    ("now", "start"),
    [
        # EST (UTC-5): 6:45 is 11:45Z, after GitHub's 10:23 slot.
        (eastern(date(2027, 1, 11), LAUNCHD[0]), utc("2027-01-11T10:13")),
        (eastern(date(2027, 1, 11), LAUNCHD[1]), utc("2027-01-11T21:27")),
        # 19:15 EST is 00:15Z the next day: the window opens the day before.
        (eastern(date(2027, 1, 11), LAUNCHD[2]), utc("2027-01-11T23:01")),
        # EDT (UTC-4)
        (eastern(date(2027, 7, 12), LAUNCHD[0]), utc("2027-07-12T10:13")),
        (eastern(date(2027, 7, 12), LAUNCHD[1]), utc("2027-07-12T21:27")),
        (eastern(date(2027, 7, 12), LAUNCHD[2]), utc("2027-07-12T23:01")),
        # A slot counts from its own minute; before 10:23 the previous day's
        # 23:11 is the latest, across a year boundary too.
        (utc("2027-01-11T10:23:00"), utc("2027-01-11T10:13")),
        (utc("2027-01-11T10:22:59"), utc("2027-01-10T23:01")),
        (utc("2027-01-11T12:41:00"), utc("2027-01-11T12:31")),
        (utc("2027-01-11T15:00:00"), utc("2027-01-11T12:31")),
        (utc("2027-01-01T00:15:00"), utc("2026-12-31T23:01")),
    ],
    ids=[
        "EST-6:45",
        "EST-17:50",
        "EST-19:15",
        "EDT-6:45",
        "EDT-17:50",
        "EDT-19:15",
        "at-slot",
        "before-first-slot",
        "at-backup-slot",
        "between-slots",
        "new-year",
    ],
)
def test_window_start(now, start):
    assert window_starts(now) == [start]


def test_every_launchd_slot_of_a_year():
    """For each launchd slot of 2027, EST and EDT and both DST switches: the
    window opens 10 minutes before GitHub's latest slot, and after the previous
    launchd slot, so a dispatch made then never suppresses this one."""
    slots = [timedelta(minutes=m) for m in daily_slots()]
    days = [date(2027, 1, 1) + timedelta(days=i) for i in range(365)]
    nows = [eastern(day, at) for day in days for at in LAUNCHD]
    for k, (now, start) in enumerate(zip(nows, window_starts(*nows), strict=True)):
        midnight = datetime.combine(now.astimezone(UTC).date(), time(), tzinfo=UTC)
        latest = max(
            midnight + d + s
            for d in (timedelta(days=-1), timedelta())
            for s in slots
            if midnight + d + s <= now
        )
        assert start == latest - timedelta(minutes=10), now
        previous = nows[k - 1] if k else eastern(date(2026, 12, 31), LAUNCHD[2])
        assert previous < start, now
