"""Injury report PDF archive (scripts/injury_pdf_archive.py), with a stub
session: no network."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import requests

from .archive_stubs import StubSession, answer, exit_code, load

PDF = b"%PDF-1.7 a report"


@pytest.fixture()
def ip(tmp_path, monkeypatch):
    mod = load("injury_pdf_archive")
    for name in ("RELEASE", "OUT", "CACHED"):
        monkeypatch.setattr(mod, name, tmp_path / name.lower())
    mod.RELEASE.mkdir()
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    return mod


def listed(ip, n: int) -> list[str]:
    """n report versions in sportsdataverse's list, 15 minutes apart; their
    file names in order."""
    stamps = pd.date_range("2026-01-05 13:00", periods=n, freq="15min")
    frame = pd.DataFrame({"report_datetime": stamps})
    frame.to_parquet(ip.RELEASE / "injury_report_2026.parquet")
    return [ip.file_name(t) for t in stamps]


def run(ip, monkeypatch, route):
    session = StubSession(route)
    monkeypatch.setattr(ip.requests, "Session", lambda: session)
    return exit_code(ip.main), session


def missing(ip) -> list[str]:
    return json.loads((ip.OUT / "missing.json").read_text())


@pytest.mark.parametrize(
    "first",
    [answer(503), answer(429), answer(200, b"<html>busy</html>")],
    ids=["503", "429", "html"],
)
def test_a_transient_failure_is_tried_again(ip, monkeypatch, first):
    (name,) = listed(ip, 1)
    code, _ = run(ip, monkeypatch, lambda *a: first)
    assert code == 1
    assert missing(ip) == []
    code, _ = run(ip, monkeypatch, lambda *a: answer(200, PDF))
    assert code == 0
    assert (ip.OUT / name).read_bytes() == PDF


def test_a_403_is_recorded_missing(ip, monkeypatch):
    names = listed(ip, 3)

    def route(method, url, params):
        return answer(403) if url.endswith(names[1]) else answer(200, PDF)

    code, _ = run(ip, monkeypatch, route)
    assert code == 0
    assert missing(ip) == [names[1]]


def test_transient_failures_stop_the_run_and_nothing_is_recorded(ip, monkeypatch):
    names = listed(ip, 40)

    def route(method, url, params):
        if url.endswith(names[0]):
            return answer(200, PDF)
        if any(url.endswith(n) for n in names[1:6]):
            return answer(403)
        return answer(503)

    code, session = run(ip, monkeypatch, route)
    assert code == 2
    # The saved one, 5 misses (not counted), then 25 transient failures.
    assert len(session.calls) == 31
    assert missing(ip) == []
    assert [p.name for p in ip.OUT.glob("*.pdf")] == [names[0]]


def test_a_block_of_missing_versions_does_not_stop_the_run(ip, monkeypatch):
    names = listed(ip, 33)
    gone, busy = names[1:31], names[31]

    def route(method, url, params):
        if any(url.endswith(n) for n in gone):
            return answer(403)
        return answer(503) if url.endswith(busy) else answer(200, PDF)

    code, session = run(ip, monkeypatch, route)
    assert code == 0  # two saved, one transient failure
    assert len(session.calls) == 33
    assert missing(ip) == sorted(gone)


def test_a_cached_copy_shows_the_cdn_still_serves_us(ip, monkeypatch):
    names = listed(ip, 3)
    ip.CACHED.mkdir()
    kept = "Injury-Report_2025-01-01_01PM.pdf"
    (ip.CACHED / kept).write_bytes(PDF)

    def route(method, url, params):
        return answer(200, PDF) if url.endswith(kept) else answer(403)

    code, session = run(ip, monkeypatch, route)
    assert code == 0
    assert missing(ip) == names
    assert len(session.calls) == 4


def test_a_failed_write_leaves_no_partial_pdf(ip, monkeypatch):
    (name,) = listed(ip, 1)

    def disk_error(fd):
        raise OSError("disk full")

    monkeypatch.setattr("os.fsync", disk_error)
    with pytest.raises(OSError, match="disk full"):
        run(ip, monkeypatch, lambda *a: answer(200, PDF))
    assert list(ip.OUT.iterdir()) == []


@pytest.mark.parametrize("have_a_file", [True, False], ids=["refused", "empty"])
def test_403s_after_the_last_saved_file_are_not_recorded_when_refused(
    ip, monkeypatch, have_a_file
):
    listed(ip, 18)
    if have_a_file:
        ip.OUT.mkdir()
        (ip.OUT / "Injury-Report_2025-01-01_01PM.pdf").write_bytes(PDF)
    code, session = run(ip, monkeypatch, lambda *a: answer(403))
    assert code == 1
    assert missing(ip) == []
    assert len(session.calls) == 18 + have_a_file  # the check of a saved file


def test_trailing_403s_are_recorded_when_a_saved_file_is_still_served(ip, monkeypatch):
    names = listed(ip, 3)

    def route(method, url, params):
        return answer(403) if url.endswith(names[2]) else answer(200, PDF)

    code, _ = run(ip, monkeypatch, route)
    assert code == 0
    assert missing(ip) == [names[2]]


def test_a_transient_failure_before_a_saved_file_is_not_recorded(ip, monkeypatch):
    names = listed(ip, 2)

    def route(method, url, params):
        return answer(503) if url.endswith(names[0]) else answer(200, PDF)

    code, _ = run(ip, monkeypatch, route)
    assert code == 0  # one saved, one failed
    assert missing(ip) == []


def test_a_dropped_connection_is_tried_4_times(ip, monkeypatch):
    (name,) = listed(ip, 1)
    waits = []
    monkeypatch.setattr(ip.time, "sleep", waits.append)
    dropped = requests.ConnectionError("connection dropped")
    code, session = run(ip, monkeypatch, lambda *a: dropped)
    assert code == 1  # no answer: transient, nothing saved
    assert len(session.calls) == 4
    assert waits == [1.0, 30, 60, 90, 120]
    assert missing(ip) == []


def test_a_dropped_connection_then_the_file(ip, monkeypatch):
    (name,) = listed(ip, 1)
    waits = []
    monkeypatch.setattr(ip.time, "sleep", waits.append)
    answers = [requests.ConnectionError("connection dropped"), answer(200, PDF)]
    code, session = run(ip, monkeypatch, lambda *a: answers.pop(0))
    assert code == 0
    assert len(session.calls) == 2
    assert waits == [1.0, 30]
    assert (ip.OUT / name).read_bytes() == PDF


def test_a_403_between_transient_failures_does_not_reset_the_count(ip, monkeypatch):
    names = listed(ip, 40)

    def route(method, url, params):
        return answer(403) if url.endswith(names[20]) else answer(503)

    code, session = run(ip, monkeypatch, route)
    assert code == 2
    assert len(session.calls) == 20 + 1 + 5  # the 25th transient failure stops it
