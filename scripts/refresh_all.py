"""Daily refresh of the local data archives.

launchd runs this every morning through the "nbaPredicts Refresh" app
(~/Applications/nbaPredictsRefresh.app: a signed copy of Python under its
own bundle id), the one program allowed to reach the external SSD; other
launchd jobs may not (macOS: "Operation not permitted"). See
scripts/launchd/com.martinez-hub.nbapredicts-refresh.plist.

Each step is independent: a failure is logged and the rest still run. A
step fails when it exits non-zero, cannot start, or runs past its time
limit; warnings it prints do not count. Each step's full output is appended
to ~/.local/share/nbapredicts/refresh/<date>_<step>.log, and the main log
gets one line per step. When any step failed, the run posts one
notification naming those steps and exits 1.

    live-sweep       finished live-log days, internal disk -> SSD
    sportsdataverse  release files that changed
    kaggle           datasets with a newer version
    polymarket       new games: events, prices (1- and 5-minute), trades (all markets)
    espn_winprob     new final games
    nba_lineups      new game days
    injury_pdfs      new report versions

Weekly (when the last success is 6.5 days old or more; a failure retries
the next morning):

    wikidata         players, teams, awards, seasons queried again
    wikipedia        new days of page views; new players' articles
    open_data        Hugging Face datasets that changed; GitHub repos pulled
    crosswalk        the id table rebuilt (new players and games)

It first checks the internal disk (where the live logger writes) and posts
a notification when space is low. It never touches the project's git, runs
one at a time (a lock on the internal disk), skips Polymarket while another
Polymarket archive is running, and exits quietly when the SSD is not
mounted.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_text  # noqa: E402

ROOT = Path("/Volumes/ExtremeSSD/nbaPredicts")
LOCK = Path.home() / ".local/share/nbapredicts/refresh.lock"
STAMPS = Path.home() / ".local/share/nbapredicts/refresh_weekly.json"
STEP_LOGS = Path.home() / ".local/share/nbapredicts/refresh"
HOURS = 3600
WEEKLY_AFTER = 6.5 * 24 * HOURS

STEPS = [
    (
        "live-sweep",
        ["-c", "from nbapredicts.cli import main; main(['live-sweep'])"],
        HOURS,
    ),
    ("sportsdataverse", ["scripts/sportsdataverse_pin.py"], 2 * HOURS),
    ("kaggle", ["scripts/kaggle_archive.py"], 2 * HOURS),
    ("polymarket events", ["scripts/polymarket_archive.py", "events"], HOURS),
    ("polymarket prices", ["scripts/polymarket_archive.py", "prices"], 4 * HOURS),
    (
        "polymarket trades",
        ["scripts/polymarket_archive.py", "trades", "--kinds", "all"],
        6 * HOURS,
    ),
    ("espn_winprob", ["scripts/espn_winprob_archive.py", "--first", "2026"], HOURS),
    ("nba_lineups", ["scripts/nba_lineups_archive.py"], HOURS),
    ("injury_pdfs", ["scripts/injury_pdf_archive.py"], 2 * HOURS),
]

WEEKLY = [
    ("wikidata", ["scripts/history_archive.py", "wikidata", "--refresh"], HOURS),
    ("wikipedia", ["scripts/wikipedia_archive.py"], 2 * HOURS),
    ("open_data", ["scripts/open_data_archive.py"], 2 * HOURS),
    ("crosswalk", ["scripts/build_crosswalk.py"], HOURS),
]


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def polymarket_busy() -> bool:
    mine = str(os.getpid())
    out = subprocess.run(
        ["pgrep", "-f", "polymarket_archive.py"], capture_output=True, text=True
    ).stdout.split()
    return any(pid != mine for pid in out)


def check_disk() -> None:
    """Log the internal disk's free space; notify when the logger is close
    to stopping (or has stopped)."""
    free = shutil.disk_usage(Path.home()).free
    log(f"internal disk: {free / 1024**3:.1f} GB free")
    try:
        import pandas as pd

        from nbapredicts.live import disk_alert, notify

        alert = disk_alert(free, {}, pd.Timestamp.now(tz="UTC"))
        if alert:
            notify(alert)
    except Exception as err:  # the alert must not stop the refresh
        log(f"disk alert failed: {err}")


def post_notification(text: str) -> None:
    """A macOS notification; a failure here must not stop the refresh."""
    try:
        from nbapredicts.live import notify

        notify(text)
    except Exception as err:
        log(f"alert failed: {err}")


def _text(out: str | bytes | None) -> str:
    # TimeoutExpired carries bytes even in text mode.
    if isinstance(out, bytes):
        return out.decode(errors="replace")
    return out or ""


def save_output(name: str, status: str, stdout: str, stderr: str) -> None:
    """Append a step's full output to its log for the day. A log that can't be
    written is reported in the main log and the run goes on."""
    try:
        STEP_LOGS.mkdir(parents=True, exist_ok=True)
        path = STEP_LOGS / f"{time.strftime('%Y-%m-%d')}_{name.replace(' ', '_')}.log"
        with open(path, "a", encoding="utf-8", errors="replace") as f:
            f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {name}: {status}\n")
            f.write(f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n")
    except Exception as err:
        log(f"{name}: step log not written: {err}")


def run_step(name: str, args: list[str], timeout: int) -> bool:
    start = time.time()
    try:
        done = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            timeout=timeout,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except subprocess.TimeoutExpired as err:
        stdout, stderr = _text(err.stdout), _text(err.stderr)
        save_output(name, f"stopped after {timeout}s", stdout, stderr)
        tail = (stderr or stdout).strip().splitlines()[-1:]
        log(f"{name}: stopped after {timeout}s {tail}")
        return False
    except Exception as err:
        log(f"{name}: could not start: {err!r}")
        return False
    status = "ok" if done.returncode == 0 else f"exit {done.returncode}"
    save_output(name, status, done.stdout or "", done.stderr or "")
    tail = (done.stderr or done.stdout).strip().splitlines()[-1:]
    log(f"{name}: {status} in {time.time() - start:.0f}s {tail}")
    return done.returncode == 0


def read_stamps() -> dict:
    """The weekly steps' last success times; a missing or unreadable file
    means every weekly step is due."""
    try:
        return json.loads(STAMPS.read_text()) if STAMPS.exists() else {}
    except (OSError, ValueError) as err:
        log(f"weekly stamps unreadable ({err}); running every weekly step")
        return {}


def main() -> None:
    check_disk()
    if not os.path.ismount("/Volumes/ExtremeSSD"):
        log("SSD not mounted; nothing to do")
        return
    try:
        os.listdir(ROOT)
    except PermissionError:
        log("no permission for the SSD: allow nbaPredicts Refresh in System Settings")
        sys.exit(1)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("another refresh is running; exiting")
            return
        for name, args, timeout in STEPS:
            if name.startswith("polymarket") and polymarket_busy():
                log(f"{name}: skipped (another Polymarket archive is running)")
                continue
            if not run_step(name, args, timeout):
                failed.append(name)
        stamps = read_stamps()
        for name, args, timeout in WEEKLY:
            if time.time() - stamps.get(name, 0) < WEEKLY_AFTER:
                continue
            if not run_step(name, args, timeout):
                failed.append(name)
                continue
            stamps[name] = time.time()
            try:
                atomic_write_text(STAMPS, json.dumps(stamps, indent=1))
            except Exception as err:
                log(f"weekly stamps not saved: {err}")
    if not failed:
        log("refresh done")
        return
    log(f"refresh done; failed: {', '.join(failed)}")
    post_notification(
        f"Archive refresh: {len(failed)} step(s) failed: {', '.join(failed)}"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
