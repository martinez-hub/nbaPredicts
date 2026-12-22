"""The daily archive driver (scripts/refresh_all.py), with stubbed steps:
no archive script runs here."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "refresh_all.py"


@pytest.fixture()
def ra(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("refresh_all", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "LOCK", tmp_path / "refresh.lock")
    monkeypatch.setattr(mod, "STAMPS", tmp_path / "refresh_weekly.json")
    monkeypatch.setattr(mod, "STEP_LOGS", tmp_path / "logs", raising=False)
    monkeypatch.setattr(mod, "check_disk", lambda: None)
    monkeypatch.setattr(mod.os.path, "ismount", lambda path: True)
    monkeypatch.setattr(mod, "STEPS", [])
    monkeypatch.setattr(mod, "WEEKLY", [])
    return mod


@pytest.fixture()
def notes(monkeypatch):
    import nbapredicts.live

    sent = []
    monkeypatch.setattr(nbapredicts.live, "notify", sent.append)
    return sent


class Steps(tuple):
    """(results, ran), with the keyword arguments of each run as .calls."""

    def __new__(cls, results, ran, calls):
        made = super().__new__(cls, (results, ran))
        made.calls = calls
        return made


@pytest.fixture()
def steps(monkeypatch):
    """Stands in for subprocess.run: each step's script name maps to
    (exit code, stdout, stderr), to an exception to raise, or to (output so
    far, exception). Output goes where the driver points it: into the file
    passed as stdout, or back to the caller when it is captured."""
    results, ran, calls = {}, [], []

    def run(cmd, **kwargs):
        script = cmd[1]
        ran.append(script)
        calls.append(kwargs)
        out = results[script]
        sink = kwargs.get("stdout")
        streamed = hasattr(sink, "write")

        def emit(text):
            if streamed:
                sink.write(text.encode())
                sink.flush()

        if isinstance(out, subprocess.TimeoutExpired):
            emit(out.output.decode() + out.stderr.decode())
            raise out
        if isinstance(out, BaseException):
            raise out
        if len(out) == 2:
            emit(out[0])
            raise out[1]
        code, stdout, stderr = out
        if streamed:
            emit(stdout + stderr)
            return subprocess.CompletedProcess(cmd, code)
        return subprocess.CompletedProcess(cmd, code, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return Steps(results, ran, calls)


def step_log(tmp_path: Path, name: str) -> str:
    (path,) = (tmp_path / "logs").glob(f"*_{name}.log")
    return path.read_text()


def test_failed_step_alerts_once_and_exits_1(ra, notes, steps, tmp_path):
    results, ran = steps
    ra.STEPS = [("bad", ["bad.py"], 60), ("good", ["good.py"], 60)]
    results["bad.py"] = (2, "partial work\n", "Traceback\nboom\n")
    results["good.py"] = (0, "fine\n", "")
    with pytest.raises(SystemExit) as stop:
        ra.main()
    assert stop.value.code == 1
    assert ran == ["bad.py", "good.py"]
    assert len(notes) == 1
    assert "bad" in notes[0] and "good" not in notes[0]
    text = step_log(tmp_path, "bad")
    assert "partial work" in text and "Traceback" in text and "boom" in text


def test_warning_with_exit_0_is_not_a_failure(ra, notes, steps):
    results, ran = steps
    ra.STEPS = [("warn", ["warn.py"], 60)]
    results["warn.py"] = (0, "", "WARNING 3 markets skipped\nERROR one page\n")
    ra.main()
    assert ran == ["warn.py"]
    assert notes == []


def test_timeout_is_a_failure_and_keeps_the_partial_output(ra, notes, steps, tmp_path):
    results, _ = steps
    ra.STEPS = [("polymarket trades", ["slow.py"], 60)]
    results["slow.py"] = subprocess.TimeoutExpired(
        ["slow.py"], 60, output=b"half done\n", stderr=b"still waiting\n"
    )
    ra.polymarket_busy = lambda: False
    with pytest.raises(SystemExit):
        ra.main()
    assert len(notes) == 1 and "polymarket trades" in notes[0]
    text = step_log(tmp_path, "polymarket_trades")
    assert "half done" in text and "still waiting" in text


def test_a_step_that_cannot_start_is_a_failure_and_the_rest_run(ra, notes, steps):
    results, ran = steps
    ra.STEPS = [("broken", ["broken.py"], 60), ("good", ["good.py"], 60)]
    results["broken.py"] = OSError("no such interpreter")
    results["good.py"] = (0, "fine\n", "")
    with pytest.raises(SystemExit):
        ra.main()
    assert ran == ["broken.py", "good.py"]
    assert len(notes) == 1 and "broken" in notes[0]


def test_an_unwritable_log_folder_does_not_stop_the_run(
    ra, notes, steps, tmp_path, monkeypatch
):
    results, ran = steps
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("")
    monkeypatch.setattr(ra, "STEP_LOGS", blocker / "logs", raising=False)
    ra.STEPS = [("one", ["one.py"], 60), ("two", ["two.py"], 60)]
    results["one.py"] = (0, "a\n", "")
    results["two.py"] = (0, "b\n", "")
    ra.main()
    assert ran == ["one.py", "two.py"]
    assert notes == []


def test_a_cut_off_stamps_file_does_not_stop_the_weekly_steps(ra, notes, steps):
    results, ran = steps
    ra.STAMPS.write_text('{"wikidata": 17')
    ra.WEEKLY = [("wikidata", ["wk.py"], 60)]
    results["wk.py"] = (0, "done\n", "")
    ra.main()
    assert ran == ["wk.py"]
    assert set(json.loads(ra.STAMPS.read_text())) == {"wikidata"}
    assert notes == []


def test_a_stamps_write_error_keeps_the_old_file_and_the_run_going(
    ra, notes, steps, monkeypatch
):
    results, ran = steps
    ra.STAMPS.write_text(json.dumps({"other": 5}))
    ra.WEEKLY = [("wikidata", ["wd.py"], 60), ("wikipedia", ["wp.py"], 60)]
    results["wd.py"] = (0, "", "")
    results["wp.py"] = (0, "", "")

    def disk_full(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(ra, "atomic_write_text", disk_full, raising=False)
    ra.main()
    assert ran == ["wd.py", "wp.py"]
    assert json.loads(ra.STAMPS.read_text()) == {"other": 5}
    assert notes == []


def test_a_notification_error_still_exits_1(ra, steps, monkeypatch):
    import nbapredicts.live

    def no_osascript(text):
        raise FileNotFoundError("osascript")

    monkeypatch.setattr(nbapredicts.live, "notify", no_osascript)
    results, _ = steps
    ra.STEPS = [("bad", ["bad.py"], 60)]
    results["bad.py"] = (1, "", "")
    with pytest.raises(SystemExit) as stop:
        ra.main()
    assert stop.value.code == 1


def test_a_failed_weekly_step_alerts_and_keeps_its_old_stamp(ra, notes, steps):
    results, _ = steps
    ra.STAMPS.write_text(json.dumps({"wikipedia": 5}))
    ra.WEEKLY = [("wikipedia", ["wp.py"], 60)]
    results["wp.py"] = (1, "", "gave up\n")
    with pytest.raises(SystemExit):
        ra.main()
    assert json.loads(ra.STAMPS.read_text()) == {"wikipedia": 5}
    assert len(notes) == 1 and "wikipedia" in notes[0]


def test_output_streams_into_the_step_log_and_survives_a_killed_driver(
    ra, notes, steps, tmp_path
):
    results, _ = steps
    ra.STEPS = [("long", ["long.py"], 60)]
    results["long.py"] = ("half done\n", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        ra.main()
    assert "half done" in step_log(tmp_path, "long")
    (kwargs,) = steps.calls
    assert kwargs["stderr"] is subprocess.STDOUT
    assert "capture_output" not in kwargs
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"


def test_the_summary_line_ends_with_the_steps_last_line(ra, notes, steps, capsys):
    results, _ = steps
    ra.STEPS = [("one", ["one.py"], 60)]
    results["one.py"] = (0, "first\n", "saved 3 files\n")
    ra.main()
    (line,) = [x for x in capsys.readouterr().out.splitlines() if " one: " in x]
    assert line.endswith("['saved 3 files']")


def test_a_busy_polymarket_skip_is_a_failure(ra, notes, steps, monkeypatch):
    results, ran = steps
    ra.STEPS = [("polymarket prices", ["prices.py"], 60)]
    monkeypatch.setattr(ra, "polymarket_busy", lambda: True)
    with pytest.raises(SystemExit) as stop:
        ra.main()
    assert stop.value.code == 1
    assert ran == []
    assert len(notes) == 1
    assert "polymarket prices" in notes[0] and "skipped" in notes[0]


def test_an_unmounted_ssd_is_reported(ra, notes, steps, monkeypatch):
    results, ran = steps
    ra.STEPS = [("one", ["one.py"], 60)]
    monkeypatch.setattr(ra.os.path, "ismount", lambda path: False)
    ra.main()
    assert ran == []
    assert len(notes) == 1 and "not mounted" in notes[0]


def test_no_permission_for_the_ssd_is_reported(ra, notes, steps, monkeypatch):
    def refused(path):
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(ra.os, "listdir", refused)
    with pytest.raises(SystemExit) as stop:
        ra.main()
    assert stop.value.code == 1
    assert len(notes) == 1 and "permission" in notes[0]


@pytest.mark.parametrize("text", ["[]", "null", '{"wikidata": "y"}'])
def test_stamps_that_are_not_a_table_of_times_read_as_empty(ra, notes, steps, text):
    results, ran = steps
    ra.STAMPS.write_text(text)
    ra.WEEKLY = [("wikidata", ["wk.py"], 60)]
    results["wk.py"] = (0, "done\n", "")
    ra.main()
    assert ran == ["wk.py"]
    stamps = json.loads(ra.STAMPS.read_text())
    assert set(stamps) == {"wikidata"} and isinstance(stamps["wikidata"], float)


def test_step_logs_older_than_30_days_are_deleted(ra, notes, steps, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    old, new = logs / "2026-10-01_kaggle.log", logs / "2026-12-19_kaggle.log"
    old.write_text("old")
    new.write_text("new")
    month_ago = time.time() - 31 * 86400
    os.utime(old, (month_ago, month_ago))
    ra.main()
    assert not old.exists() and new.exists()


def test_a_prune_error_does_not_stop_the_run(ra, notes, steps, tmp_path, monkeypatch):
    results, ran = steps
    logs = tmp_path / "logs"
    logs.mkdir()
    old = logs / "2026-10-01_kaggle.log"
    old.write_text("old")
    month_ago = time.time() - 31 * 86400
    os.utime(old, (month_ago, month_ago))

    def locked(self, missing_ok=False):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", locked)
    ra.STEPS = [("one", ["one.py"], 60)]
    results["one.py"] = (0, "a\n", "")
    ra.main()
    assert ran == ["one.py"]
    assert notes == []


class FullDisk:
    """A step log on a disk that fills up: writes from the fail_at-th on (1 is
    the header) raise, and so do flush and close after that."""

    def __init__(self, path: Path, fail_at: int):
        self.f, self.fail_at = open(path, "a+b"), fail_at
        self.writes, self.full = 0, False

    def write(self, data):
        self.writes += 1
        if self.writes >= self.fail_at:
            self.full = True
            raise OSError(28, "No space left on device")
        return self.f.write(data)

    def flush(self):
        if self.full:
            raise OSError(28, "No space left on device")
        self.f.flush()

    def close(self):
        self.f.close()
        if self.full:
            raise OSError(28, "No space left on device")

    def __getattr__(self, name):
        return getattr(self.f, name)


@pytest.mark.parametrize("fail_at", [1, 3], ids=["header", "footer"])
def test_a_full_disk_does_not_fail_a_good_step(
    ra, notes, steps, tmp_path, monkeypatch, fail_at
):
    results, ran = steps
    monkeypatch.setattr(
        ra, "open_step_log", lambda name: FullDisk(tmp_path / "step.log", fail_at)
    )
    ra.STEPS = [("one", ["one.py"], 60)]
    results["one.py"] = (0, "fine\n", "")
    ra.main()
    assert ran == ["one.py"]
    assert notes == []
    # With no room for the header, the step's output is held in memory instead.
    assert ("capture_output" in steps.calls[0]) is (fail_at == 1)


def test_the_summary_keeps_300_characters_of_the_last_line(ra, notes, steps, capsys):
    results, _ = steps
    ra.STEPS = [("one", ["one.py"], 60)]
    results["one.py"] = (0, "x" * 1000 + "\n", "")
    ra.main()
    (line,) = [x for x in capsys.readouterr().out.splitlines() if " one: " in x]
    assert "x" * 300 in line and "x" * 301 not in line


def test_starts_without_src_on_the_path():
    # -I ignores PYTHONPATH and -S skips site-packages (and so any installed
    # copy of the package): only the script can put its own src/ on the path.
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('refresh_all', sys.argv[1])\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "print(sys.modules['nbapredicts.archive_io'].__file__)\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(SCRIPT)],
        capture_output=True,
        text=True,
        check=True,
    )
    src = SCRIPT.parents[1] / "src" / "nbapredicts" / "archive_io.py"
    assert done.stdout.strip() == str(src)


def test_polymarket_busy_matches_only_the_archive_script(ra, monkeypatch):
    import re

    seen = {}

    def fake_run(args, **kw):
        seen["pattern"] = args[2]
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="")

    monkeypatch.setattr(ra.subprocess, "run", fake_run)
    assert ra.polymarket_busy() is False
    pattern = re.compile(seen["pattern"])
    assert pattern.search("/x/python scripts/polymarket_archive.py prices")
    assert pattern.search(
        "python /Volumes/ExtremeSSD/nbaPredicts/scripts/polymarket_archive.py"
    )
    assert not pattern.search("python -m pytest tests/test_polymarket_archive.py")
    assert not pattern.search("grep -n polymarket_archive.py refresh.log")
