"""The daily archive driver (scripts/refresh_all.py), with stubbed steps:
no archive script runs here."""

from __future__ import annotations

import importlib.util
import json
import subprocess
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


@pytest.fixture()
def steps(monkeypatch):
    """Stands in for subprocess.run: each step's script name maps to
    (exit code, stdout, stderr) or to an exception to raise."""
    results, ran = {}, []

    def run(cmd, **kwargs):
        script = cmd[1]
        ran.append(script)
        out = results[script]
        if isinstance(out, BaseException):
            raise out
        code, stdout, stderr = out
        return subprocess.CompletedProcess(cmd, code, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return results, ran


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
