"""NBA daily lineups archive (scripts/nba_lineups_archive.py), with a stub
session and stub games: no network."""

from __future__ import annotations

import gzip
import json
import logging
import sys
from datetime import timedelta

import pandas as pd
import pytest

from .archive_stubs import StubSession, answer, exit_code, load

TODAY = pd.Timestamp.now(tz="America/New_York").date()
LINEUPS = json.dumps({"games": [{"gameId": "1"}]}).encode()


class Store:
    days: list = []

    def __init__(self, path):
        pass

    def load(self, name):
        return pd.DataFrame({"date": Store.days})


@pytest.fixture()
def lu(tmp_path, monkeypatch):
    mod = load("nba_lineups_archive")
    monkeypatch.setattr(mod, "OUT", tmp_path / "nba_lineups")
    monkeypatch.setattr(mod, "Store", Store)
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    since = TODAY - timedelta(days=60)
    monkeypatch.setattr(sys, "argv", ["nba_lineups_archive.py", "--since", str(since)])
    return mod


def run(lu, monkeypatch, days, route):
    Store.days = days
    session = StubSession(route)
    monkeypatch.setattr(lu.requests, "Session", lambda: session)
    return exit_code(lu.main)


def day(n: int):
    return TODAY - timedelta(days=n)


def stamp(d) -> str:
    return d.strftime("%Y%m%d")


def missing(lu) -> list[str]:
    return json.loads((lu.OUT / "missing_days.json").read_text())


def test_an_html_page_is_not_saved_and_is_asked_again(lu, monkeypatch):
    page = answer(200, b"<html>Access Denied</html>", {"content-type": "text/html"})
    assert run(lu, monkeypatch, [day(1)], lambda *a: page) == 1
    assert not (lu.OUT / f"{day(1)}.json.gz").exists()
    assert missing(lu) == []
    assert run(lu, monkeypatch, [day(1)], lambda *a: answer(200, LINEUPS)) == 0
    with gzip.open(lu.OUT / f"{day(1)}.json.gz", "rt") as f:
        assert json.load(f) == json.loads(LINEUPS)


@pytest.mark.parametrize("status", [301, 302, 404])
def test_no_file_is_permanent_only_for_an_old_day(lu, monkeypatch, status):
    recent, old = day(1), day(30)
    assert run(lu, monkeypatch, [recent, old], lambda *a: answer(status)) == 0
    assert missing(lu) == [str(old)]


def test_no_file_yet_for_a_recent_day_is_pending_not_a_failure(lu, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    assert run(lu, monkeypatch, [day(1)], lambda *a: answer(404)) == 0
    assert missing(lu) == []
    assert "1 pending" in caplog.text
    assert run(lu, monkeypatch, [day(1)], lambda *a: answer(200, LINEUPS)) == 0
    assert (lu.OUT / f"{day(1)}.json.gz").exists()


def test_no_file_for_an_old_day_alone_is_not_a_failure(lu, monkeypatch):
    assert run(lu, monkeypatch, [day(30)], lambda *a: answer(302)) == 0
    assert missing(lu) == [str(day(30))]


def test_a_server_error_does_not_stop_the_other_days(lu, monkeypatch):
    bad, good = day(2), day(1)

    def route(method, url, params):
        return answer(503) if stamp(bad) in url else answer(200, LINEUPS)

    assert run(lu, monkeypatch, [bad, good], route) == 0
    assert (lu.OUT / f"{good}.json.gz").exists()
    assert not (lu.OUT / f"{bad}.json.gz").exists()
    assert missing(lu) == []


def test_a_failed_write_leaves_no_partial_file(lu, monkeypatch):
    def disk_error(fd):
        raise OSError("disk full")

    monkeypatch.setattr("os.fsync", disk_error)
    with pytest.raises(OSError, match="disk full"):
        run(lu, monkeypatch, [day(1)], lambda *a: answer(200, LINEUPS))
    assert not list(lu.OUT.glob("*.json.gz"))
