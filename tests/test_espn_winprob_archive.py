"""ESPN win-probability archive (scripts/espn_winprob_archive.py), with a
stub client and stub games: no network."""

from __future__ import annotations

import gzip
import json
import logging
import sys

import pandas as pd
import pytest

from .archive_stubs import exit_code, load

NOW = pd.Timestamp.now(tz="UTC")
FEED = [{"playId": "1", "homeWinPercentage": 0.6, "tiePercentage": 0.0}]


class Client:
    """Serves a summary per game id: a dict, or an exception to raise."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def get(self, path, event):
        self.asked.append(event)
        out = self.answers[event]
        if isinstance(out, BaseException):
            raise out
        return out


def games(rows):
    """rows: (game_id, season, days since the start)."""
    return pd.DataFrame(
        {
            "game_id": [g for g, _, _ in rows],
            "season": [s for _, s, _ in rows],
            "status": "final",
            "start": [NOW - pd.Timedelta(days=d) for _, _, d in rows],
        }
    )


class Store:
    table = None

    def __init__(self, path):
        pass

    def load(self, name):
        return Store.table


@pytest.fixture()
def wp(tmp_path, monkeypatch):
    mod = load("espn_winprob_archive")
    monkeypatch.setattr(mod, "OUT", tmp_path / "espn_winprob")
    monkeypatch.setattr(mod, "Store", Store)
    monkeypatch.setattr(sys, "argv", ["espn_winprob_archive.py", "--first", "2026"])
    return mod


def run(wp, monkeypatch, table, client):
    Store.table = table
    monkeypatch.setattr(wp, "ESPNClient", lambda **kwargs: client)
    return exit_code(wp.main)


def records(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def test_every_request_failing_exits_1(wp, monkeypatch):
    table = games([("1", 2027, 1), ("2", 2027, 1), ("3", 2027, 1)])
    client = Client({g: RuntimeError("HTTP 503 for summary") for g in "123"})
    assert run(wp, monkeypatch, table, client) == 1
    path = wp.OUT / "2027.jsonl.gz"
    assert not path.exists() or records(path) == []


def test_the_summary_counts_saved_games_not_games_tried(wp, monkeypatch, caplog):
    table = games([("1", 2027, 1), ("2", 2027, 1), ("3", 2027, 1)])
    ok = {"winprobability": FEED}
    client = Client({"1": ok, "2": ok, "3": RuntimeError("HTTP 503")})
    caplog.set_level(logging.INFO)
    assert run(wp, monkeypatch, table, client) == 0
    assert [r["game_id"] for r in records(wp.OUT / "2027.jsonl.gz")] == ["1", "2"]
    assert "2 saved, 1 failed" in caplog.text


def test_a_recent_empty_feed_is_not_saved_and_is_asked_again(wp, monkeypatch):
    table = games([("1", 2027, 1)])
    client = Client({"1": {"winprobability": []}})
    assert run(wp, monkeypatch, table, client) == 1
    client.answers["1"] = {"winprobability": FEED}
    assert run(wp, monkeypatch, table, client) == 0
    assert client.asked == ["1", "1"]
    (rec,) = records(wp.OUT / "2027.jsonl.gz")
    assert rec["winprobability"][0]["home"] == 0.6


@pytest.mark.parametrize("days_ago", [5, 10, 25])
def test_an_empty_feed_within_30_days_is_pending_not_saved(
    wp, monkeypatch, caplog, days_ago
):
    # A quiet day: nothing else to save, and the game's feed may never fill.
    caplog.set_level(logging.INFO)
    table = games([("1", 2027, days_ago)])
    client = Client({"1": {"winprobability": []}})
    assert run(wp, monkeypatch, table, client) == 0
    assert not (wp.OUT / "2027.jsonl.gz").exists()
    assert "0 saved, 0 failed, 1 pending" in caplog.text
    assert run(wp, monkeypatch, table, client) == 0
    assert client.asked == ["1", "1"]


def test_an_old_empty_feed_is_saved(wp, monkeypatch):
    table = games([("1", 2026, 60)])
    client = Client({"1": {"winprobability": [], "predictor": {"x": 1}}})
    assert run(wp, monkeypatch, table, client) == 0
    (rec,) = records(wp.OUT / "2026.jsonl.gz")
    assert rec["winprobability"] == [] and rec["predictor"] == {"x": 1}


def test_new_records_follow_the_saved_ones(wp, monkeypatch):
    client = Client({"1": {"winprobability": FEED}, "2": {"winprobability": FEED}})
    assert run(wp, monkeypatch, games([("1", 2027, 2)]), client) == 0
    table = games([("1", 2027, 2), ("2", 2027, 1)])
    assert run(wp, monkeypatch, table, client) == 0
    assert client.asked == ["1", "2"]
    assert [r["game_id"] for r in records(wp.OUT / "2027.jsonl.gz")] == ["1", "2"]


def test_a_failed_write_leaves_the_season_file_as_it_was(wp, monkeypatch):
    client = Client({"1": {"winprobability": FEED}, "2": {"winprobability": FEED}})
    assert run(wp, monkeypatch, games([("1", 2027, 2)]), client) == 0
    path = wp.OUT / "2027.jsonl.gz"
    before = path.read_bytes()

    def disk_error(fd):
        raise OSError("disk full")

    monkeypatch.setattr("os.fsync", disk_error)
    table = games([("1", 2027, 2), ("2", 2027, 1)])
    with pytest.raises(OSError, match="disk full"):
        run(wp, monkeypatch, table, client)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "damage",
    [lambda b: b[:-20], lambda b: b[:10] + b"\xff" * 4 + b[14:]],
    ids=["cut off", "corrupt"],
)
def test_an_unreadable_season_file_is_left_alone_and_the_rest_run(
    wp, monkeypatch, damage
):
    wp.OUT.mkdir(parents=True)
    cut = wp.OUT / "2026.jsonl.gz"
    whole = gzip.compress(b'{"game_id": "1", "winprobability": []}\n' * 50)
    cut.write_bytes(damage(whole))
    before = cut.read_bytes()
    table = games([("2", 2026, 300), ("3", 2027, 1)])
    client = Client({"2": {"winprobability": FEED}, "3": {"winprobability": FEED}})
    assert run(wp, monkeypatch, table, client) == 1
    assert cut.read_bytes() == before
    assert client.asked == ["3"]
    assert [r["game_id"] for r in records(wp.OUT / "2027.jsonl.gz")] == ["3"]
