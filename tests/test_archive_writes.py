"""What the archive scripts write: each file's exact contents, and that a
write replaces the file whole or not at all. Stubs, no network."""

from __future__ import annotations

import gzip
import json
import time

import pytest

from .archive_stubs import SCRIPTS, StubSession, answer, exit_code, load


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)


@pytest.fixture()
def pa():
    return load("polymarket_archive")


def unzipped(path) -> bytes:
    return gzip.decompress(path.read_bytes())


def test_polymarket_json_is_gzipped_json_dumps(pa, tmp_path):
    path = tmp_path / "events" / "a.json.gz"
    obj = {"id": "9", "markets": [{"p": 0.5, "q": None, "s": "é"}]}
    pa.write_json(path, obj)
    assert unzipped(path) == json.dumps(obj).encode()
    assert pa.read_json(path) == obj
    # The saved-before-close rule reads the write time from the mtime.
    assert abs(path.stat().st_mtime - time.time()) < 60
    pa.write_json(path, [1])
    assert pa.read_json(path) == [1]
    assert [p.name for p in path.parent.iterdir()] == ["a.json.gz"]


def test_polymarket_json_does_not_touch_a_file_at_the_suffix_swapped_name(pa, tmp_path):
    other = tmp_path / "a.json.tmp"
    other.write_text("another file")
    pa.write_json(tmp_path / "a.json.gz", {"a": 1})
    assert other.read_text() == "another file"


def test_a_failed_json_write_keeps_the_old_file_and_leaves_no_temp(pa, tmp_path):
    path = tmp_path / "a.json.gz"
    pa.write_json(path, {"old": True})
    with pytest.raises(TypeError):
        pa.write_json(path, {"new": object()})
    assert pa.read_json(path) == {"old": True}
    assert [p.name for p in tmp_path.iterdir()] == ["a.json.gz"]


def test_polymarket_trades_file_bytes(pa, tmp_path, monkeypatch):
    import sys
    from datetime import UTC, datetime

    monkeypatch.setattr(pa, "OUT", tmp_path)
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    market = {"id": "7", "conditionId": "0x7", "closedTime": now}
    monkeypatch.setattr(pa, "markets", lambda kinds, skipped=None: [("s", market)])
    rows = [
        {"timestamp": 2, "side": "BUY", "outcome_index": 0, "price": 0.5},
        {"timestamp": 1, "side": "SELL", "outcome_index": 1, "price": 0.4, "size": 3},
    ]
    body = json.dumps({"data": rows, "pagination": {}}).encode()
    session = StubSession(lambda *a: answer(200, body))
    monkeypatch.setattr(pa.requests, "Session", lambda: session)
    monkeypatch.setattr(sys, "argv", ["polymarket_archive.py", "trades"])
    assert exit_code(pa.main) == 0
    assert unzipped(tmp_path / "trades" / "s" / "7.csv.gz") == (
        b"timestamp,side,outcome_index,price,size\r\n1,SELL,1,0.4,3\r\n2,BUY,0,0.5,\r\n"
    )


def test_wikipedia_record_bytes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    wk = load("wikipedia_archive")
    dest = tmp_path / "Q1.json.gz"
    record = {"wikidata": "Q1", "views": [{"day": "20260101", "views": 3}]}
    dest.write_bytes(gzip.compress(json.dumps(record).encode()))
    assert wk.add_days(dest, {"20260101": 9, "20260102": 4}) == 1
    record["views"].append({"day": "20260102", "views": 4})
    assert unzipped(dest) == json.dumps(record).encode()
    assert [p.name for p in tmp_path.iterdir()] == ["Q1.json.gz"]


def test_bluesky_file_bytes(tmp_path, monkeypatch):
    bh = load("bluesky_history")
    monkeypatch.setattr(bh, "OUT", tmp_path / "bluesky")
    monkeypatch.setattr(bh, "BLUESKY_ACCOUNTS", ["a.bsky.social"])
    rows = [
        {"key": "k1", "text": "Out tonight é 🏀", "indexed_at": "2026-12-01T00:00Z"},
        {"key": "k2", "text": "line\ntwo, three", "indexed_at": "2026-12-02T00:00Z"},
    ]
    monkeypatch.setattr(bh, "account_history", lambda s, handle: rows)
    bh.main()
    assert (
        unzipped(tmp_path / "bluesky" / "a.bsky.social.csv.gz")
        == (
            "key,text,indexed_at\r\n"
            "k1,Out tonight é 🏀,2026-12-01T00:00Z\r\n"
            'k2,"line\ntwo, three",2026-12-02T00:00Z\r\n'
        ).encode()
    )


def test_wikidata_table_text(tmp_path, monkeypatch):
    ha = load("history_archive")
    monkeypatch.setattr(ha, "OUT", tmp_path)
    monkeypatch.setattr(ha, "QUERIES", {"teams": "q"})
    rows = [{"t": "Q1", "tLabel": "Celtics é"}]
    monkeypatch.setattr(ha, "wikidata_rows", lambda s, query: rows)
    ha.wikidata(None, refresh=True)
    path = tmp_path / "wikidata" / "teams.json"
    assert path.read_bytes() == json.dumps(rows).encode()
    assert [p.name for p in path.parent.iterdir()] == ["teams.json"]


def test_rapm_play_by_play_bytes(tmp_path, monkeypatch):
    import pandas as pd

    rm = load("rapm")
    monkeypatch.setattr(rm, "PBP", tmp_path / "pbp")
    games = pd.DataFrame(
        {"game_id": ["401"], "status": ["final"], "start": [1], "season": [2025]}
    )

    class Store:
        def __init__(self, root):
            pass

        def load(self, name):
            return games

    class Client:
        def __init__(self, cache_dir):
            pass

        def get(self, kind, event):
            return {"plays": [{"id": "1", "text": "é"}]}

    monkeypatch.setattr("nbapredicts.collect.Store", Store)
    monkeypatch.setattr("nbapredicts.espn.ESPNClient", Client)
    monkeypatch.setattr(rm, "compact", lambda data: {"plays": data["plays"], "n": 1})
    rm.fetch(smoke=False, workers=1)
    out = {"plays": [{"id": "1", "text": "é"}], "n": 1}
    path = tmp_path / "pbp" / "01" / "401.json.gz"
    assert unzipped(path) == json.dumps(out, separators=(",", ":")).encode()
    assert [p.name for p in path.parent.iterdir()] == ["401.json.gz"]


@pytest.mark.parametrize("stored_gzipped", [False, True])
def test_text_history_copy_bytes(tmp_path, monkeypatch, stored_gzipped):
    th = load("text_history")
    monkeypatch.setattr(th, "RAW", tmp_path)
    (tmp_path / "snapshots.json").write_text(
        json.dumps({"espn_injuries": [["20100101000000", "espn.go.com/x"]]})
    )
    page = b"<html>Injuries \xc3\xa9</html>"
    body = gzip.compress(page) if stored_gzipped else page
    monkeypatch.setattr(th, "get", lambda session, url: answer(200, body))
    th.fetch(workers=1)
    path = th.raw_path("espn_injuries", "20100101000000")
    assert unzipped(path) == page
    assert [p.name for p in path.parent.iterdir()] == [path.name]
