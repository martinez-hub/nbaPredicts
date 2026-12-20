"""Daily refresh of the local data archives.

launchd runs this every morning through the "nbaPredicts Refresh" app
(~/Applications/nbaPredictsRefresh.app: a signed copy of Python under its
own bundle id), the one program allowed to reach the external SSD; other
launchd jobs may not (macOS: "Operation not permitted"). See
scripts/launchd/com.martinez-hub.nbapredicts-refresh.plist.

Each step is independent: a failure is logged and the rest still run. A
step fails when it exits non-zero, cannot start, or runs past its time
limit; warnings it prints do not count. A Polymarket step skipped because
another Polymarket archive is running counts as failed too. Each step's
output (stdout and stderr together) is written straight into
~/.local/share/nbapredicts/refresh/<date>_<step>.log as it runs, so a run
that is stopped still leaves it; the main log gets one line per step, ending
with the step's last line. Step logs older than 30 days are deleted. When
any step failed, the run posts one notification naming those steps and
exits 1.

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
Polymarket archive is running, and posts a notification and stops when the
SSD's project folder cannot be read. launchd starts this script from the SSD,
so while the SSD is missing it cannot start at all and only launchd's own log
records the miss.
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# launchd's PYTHONPATH names src/; without it the refresh must still start
# and report, so it finds the package next to this script.
if importlib.util.find_spec("nbapredicts") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nbapredicts.archive_io import atomic_write_text  # noqa: E402

ROOT = Path("/Volumes/ExtremeSSD/nbaPredicts")
LOCK = Path.home() / ".local/share/nbapredicts/refresh.lock"
STAMPS = Path.home() / ".local/share/nbapredicts/refresh_weekly.json"
STEP_LOGS = Path.home() / ".local/share/nbapredicts/refresh"
HOURS = 3600
KEEP_LOGS = 30 * 24 * HOURS  # step logs older than this are deleted
TAIL_BYTES = 1 << 16  # how much of a step log is read back for its last line
TAIL_CHARS = 300  # how much of that line goes into the main log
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
        ["pgrep", "-f", r"(^|[ /])scripts/polymarket_archive\.py( |$)"],
        capture_output=True,
        text=True,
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


def prune_logs() -> None:
    """Delete step logs older than KEEP_LOGS: they sit on the internal disk,
    where the live logger stops when space runs low."""
    cutoff = time.time() - KEEP_LOGS
    try:
        old = [p for p in STEP_LOGS.glob("*.log") if p.stat().st_mtime < cutoff]
    except Exception as err:
        log(f"step logs not pruned: {err}")
        return
    for path in old:
        try:
            path.unlink()
        except Exception as err:
            log(f"step log not deleted: {err}")


def open_step_log(name: str):
    """The step's log for the day, opened to append and read back; None when
    it cannot be opened."""
    try:
        STEP_LOGS.mkdir(parents=True, exist_ok=True)
        path = STEP_LOGS / f"{time.strftime('%Y-%m-%d')}_{name.replace(' ', '_')}.log"
        return open(path, "a+b")
    except Exception as err:
        log(f"{name}: step log not written: {err}")
        return None


def mark(f, text: str) -> bool:
    """Write a marker line into a step log; False when the disk refuses it
    (a full disk must not fail a step that ran)."""
    try:
        f.write(text.encode())
        f.flush()
    except OSError as err:
        log(f"step log line not written: {err}")
        return False
    return True


def close_log(f) -> None:
    try:
        f.close()
    except OSError as err:
        log(f"step log not closed cleanly: {err}")


def last_line(f, start: int) -> list[str]:
    """The last non-empty line written to f after offset start, as a list
    (empty when there is none or it cannot be read)."""
    try:
        f.flush()
        end = f.seek(0, os.SEEK_END)
        f.seek(max(start, end - TAIL_BYTES))
        text = f.read().decode(errors="replace")
    except Exception:
        return []
    return text.strip().splitlines()[-1:]


def run_captured(name: str, args: list[str], timeout: int) -> tuple[str, list]:
    """Run a step with its output held in memory, when its log cannot be
    written: (status, its last line)."""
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
        out = err.stderr or err.stdout or b""  # bytes, even in text mode
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        return f"stopped after {timeout}s", out.strip().splitlines()[-1:]
    status = "ok" if done.returncode == 0 else f"exit {done.returncode}"
    return status, (done.stderr or done.stdout).strip().splitlines()[-1:]


def run_logged(name: str, args: list[str], timeout: int, f) -> tuple[str, list]:
    """Run a step with stdout and stderr written straight into its log f,
    after its header: (status, its last line). The step's Python runs
    unbuffered, so the log keeps the order lines were written in and loses
    nothing if the step is killed."""
    start = f.tell()
    try:
        done = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            timeout=timeout,
            stdout=f,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        status = "ok" if done.returncode == 0 else f"exit {done.returncode}"
    except subprocess.TimeoutExpired:
        status = f"stopped after {timeout}s"
    tail = last_line(f, start)
    mark(f, f"=== {status}\n")
    return status, tail


def run_step(name: str, args: list[str], timeout: int) -> bool:
    start = time.time()
    f = open_step_log(name)
    header = f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {name}\n"
    if f is not None and not mark(f, header):
        close_log(f)
        f = None  # no room for the log: hold the output in memory instead
    try:
        if f is None:
            status, tail = run_captured(name, args, timeout)
        else:
            try:
                status, tail = run_logged(name, args, timeout, f)
            finally:
                close_log(f)
    except Exception as err:
        log(f"{name}: could not start: {err!r}")
        return False
    tail = [line[:TAIL_CHARS] for line in tail]
    if status.startswith("stopped"):
        log(f"{name}: {status} {tail}")
    else:
        log(f"{name}: {status} in {time.time() - start:.0f}s {tail}")
    return status == "ok"


def read_stamps() -> dict:
    """The weekly steps' last success times. A missing or unreadable file, or
    one that is not a table of times, means every weekly step is due."""
    try:
        stamps = json.loads(STAMPS.read_text()) if STAMPS.exists() else {}
    except (OSError, ValueError) as err:
        log(f"weekly stamps unreadable ({err}); running every weekly step")
        return {}
    if not isinstance(stamps, dict) or not all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in stamps.values()
    ):
        log(f"weekly stamps are not times ({str(stamps)[:80]}); running every one")
        return {}
    return stamps


def main() -> None:
    check_disk()
    prune_logs()
    if not os.path.ismount("/Volumes/ExtremeSSD"):
        log("SSD not mounted; nothing to do")
        post_notification("Archive refresh: the SSD is not mounted; nothing ran")
        return
    try:
        os.listdir(ROOT)
    except PermissionError:
        log("no permission for the SSD: allow nbaPredicts Refresh in System Settings")
        post_notification(
            "Archive refresh: no permission for the SSD; allow nbaPredicts "
            "Refresh in System Settings"
        )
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
                failed.append(f"{name} (skipped: another Polymarket archive ran)")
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
