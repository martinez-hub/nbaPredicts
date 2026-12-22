"""Price history from the Data API (scripts/polymarket_archive.py)."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from .archive_stubs import StubSession, answer, exit_code

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "polymarket_archive.py"


@pytest.fixture()
def pa():
    spec = importlib.util.spec_from_file_location("polymarket_archive", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeAPI:
    """Serves one token: 1-minute points from ``fine_from`` on, 5-minute
    points everywhere, pages of at most ``page`` points."""

    def __init__(self, fine_from: int | None, page: int = 10000):
        self.fine_from, self.page, self.calls = fine_from, page, []

    def __call__(self, session, method, url, pause=None, params=None, **kw):
        self.calls.append(dict(params))
        start, end, bucket = params["start"], params["end"], params["bucket_seconds"]
        first = start - start % bucket + (bucket if start % bucket else 0)
        if bucket == 60:
            if self.fine_from is None:
                pts = []
            else:
                lo = max(first, self.fine_from)
                pts = list(range(lo, end, 60))
        else:
            pts = list(range(first, end, bucket))
        offset = int(params.get("cursor") or 0)
        chunk = pts[offset : offset + self.page]
        more = offset + self.page < len(pts)
        return {
            "data": [
                {"timestamp": t, "price": 0.5, "resolution_seconds": bucket}
                for t in chunk
            ],
            "pagination": {"next_cursor": str(offset + self.page) if more else None},
        }


T0 = datetime(2026, 12, 1, tzinfo=UTC)


def test_fine_points_with_coarse_before_them(pa, monkeypatch):
    end = T0 + timedelta(days=10)
    fine_from = int((T0 + timedelta(days=7)).timestamp())
    api = FakeAPI(fine_from)
    monkeypatch.setattr(pa, "request", api)
    hist = pa.price_history(None, "tok", T0, end)
    ts = [p["t"] for p in hist]
    assert ts == sorted(set(ts))
    coarse = [p for p in hist if p["r"] == 300]
    fine = [p for p in hist if p["r"] == 60]
    assert coarse and fine
    assert max(p["t"] for p in coarse) < fine_from <= min(p["t"] for p in fine)
    assert coarse[0]["t"] == int(T0.timestamp())
    assert fine[-1]["t"] == int(end.timestamp()) - 60
    # The 1-minute request asks for the last six days only.
    first = api.calls[0]
    assert first["bucket_seconds"] == 60
    assert first["start"] == int((end - timedelta(days=6)).timestamp())


def test_expired_minutes_fall_back_to_five_minutes_in_chunks(pa, monkeypatch):
    end = T0 + timedelta(days=20)
    api = FakeAPI(None)
    monkeypatch.setattr(pa, "request", api)
    hist = pa.price_history(None, "tok", T0, end)
    assert {p["r"] for p in hist} == {300}
    assert len(hist) == 20 * 288
    coarse_calls = [c for c in api.calls if c["bucket_seconds"] == 300]
    assert len(coarse_calls) == 2  # 14 days, then 6
    assert all(c["end"] - c["start"] <= 15 * 86400 for c in api.calls)


def test_pages_are_followed(pa, monkeypatch):
    end = T0 + timedelta(days=2)
    api = FakeAPI(int(T0.timestamp()), page=1000)
    monkeypatch.setattr(pa, "request", api)
    hist = pa.price_history(None, "tok", T0, end)
    assert len(hist) == 2 * 1440
    assert sum(c["bucket_seconds"] == 60 for c in api.calls) == 3


def test_priority_moneylines_first_then_oldest(pa):
    def job(kind, slug):
        return (Path("x"), "t", {"sportsMarketType": kind}, slug)

    jobs = [
        job("points", "nba-aaa-bbb-2026-12-10"),
        job("totals", "nba-aaa-bbb-2026-12-12"),
        job("moneyline", "nba-ccc-ddd-2026-12-14"),
        job(None, "nba-eee-fff-2026-12-11"),
        job("spreads", "nba-aaa-bbb-2026-12-11"),
    ]
    order = [
        (j[2]["sportsMarketType"], j[3][-10:]) for j in sorted(jobs, key=pa._priority)
    ]
    assert order == [
        (None, "2026-12-11"),
        ("moneyline", "2026-12-14"),
        ("spreads", "2026-12-11"),
        ("totals", "2026-12-12"),
        ("points", "2026-12-10"),
    ]


# --------------------------------------------------------------------------
# Failures are counted and reach the exit code (stub sessions, no network)
# --------------------------------------------------------------------------


def _iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def _market(i: int, end: datetime, kind: str = "totals", **extra) -> dict:
    return {
        "id": str(i),
        "conditionId": f"0x{i}",
        "sportsMarketType": kind,
        "clobTokenIds": json.dumps([f"t{i}", f"t{i}-no"]),
        "startDate": _iso(end - timedelta(days=1)),
        "closedTime": _iso(end),
        "closed": True,
        **extra,
    }


SLUG = "nba-bos-nyk-2026-12-10"
NOW = datetime.now(UTC)


def _serve(pa, monkeypatch, todo: list) -> None:
    """Stand in for markets(): these (slug, market) pairs, no event files."""
    monkeypatch.setattr(pa, "markets", lambda kinds, skipped=None: todo)


@pytest.fixture()
def pm(pa, tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "OUT", tmp_path / "polymarket")
    pa.OUT.mkdir()
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return pa


def _run(pa, monkeypatch, session, *argv):
    monkeypatch.setattr(pa.requests, "Session", lambda: session)
    monkeypatch.setattr(sys, "argv", ["polymarket_archive.py", *argv])
    return exit_code(pa.main)


def _trades_page(method, url, params):
    if params["condition"] == "0x0":
        return answer(410)
    row = {"timestamp": 1, "side": "BUY", "outcome_index": 0, "price": 0.5}
    return answer(body=json.dumps({"data": [row], "pagination": {}}).encode())


def test_trades_that_all_fail_exit_1(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(3)]
    _serve(pm, monkeypatch, todo)
    session = StubSession(lambda method, url, params: answer(410))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 1
    assert len(session.calls) == 3
    assert not list(pm.OUT.rglob("*.csv.gz"))


@pytest.mark.parametrize(
    "argv", [("prices",), ("trades", "--kinds", "all")], ids=["prices", "trades"]
)
def test_a_refusal_stops_the_run_with_exit_2(pm, monkeypatch, argv):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(3)]
    _serve(pm, monkeypatch, todo)
    session = StubSession(lambda method, url, params: answer(403))
    assert _run(pm, monkeypatch, session, *argv) == 2
    assert len(session.calls) == 1


def test_trades_with_most_saved_exit_0(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(3)]
    _serve(pm, monkeypatch, todo)
    session = StubSession(_trades_page)
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert len(list(pm.OUT.rglob("*.csv.gz"))) == 2


def test_trades_stop_after_failures_in_a_row(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(30)]
    _serve(pm, monkeypatch, todo)
    session = StubSession(lambda method, url, params: answer(410))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 1
    assert len(session.calls) == pm.FAILURES_IN_A_ROW == 10


class Prices:
    """Stands in for price_history: the points to serve, per token."""

    def __init__(self, points=None, fail=()):
        self.points, self.fail, self.asked = points or {}, set(fail), []

    def __call__(self, session, token, start, end):
        self.asked.append(token)
        if token in self.fail:
            raise RuntimeError(f"{token} kept failing")
        return list(self.points.get(token, []))


def _price_file(pa, i: int):
    return pa.OUT / "prices" / SLUG / f"{i}_0.json.gz"


def test_an_empty_price_answer_fails_and_is_asked_again(pm, monkeypatch):
    _serve(pm, monkeypatch, [(SLUG, _market(1, NOW))])
    prices = Prices()
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 1
    # Still empty on the next run: asked again, and not a new failure.
    assert _run(pm, monkeypatch, session, "prices") == 0
    point = {"t": 1, "p": 0.5, "r": 300}
    prices.points["t1"] = [point]
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert prices.asked == ["t1", "t1", "t1"]
    assert pm.read_json(_price_file(pm, 1))["history"] == [point]


def test_an_old_empty_price_file_is_not_asked_again(pm, monkeypatch):
    old = NOW - timedelta(days=200)
    _serve(pm, monkeypatch, [(SLUG, _market(1, old))])
    pm.write_json(_price_file(pm, 1), {"market": "1", "token": "t1", "history": []})
    prices = Prices()
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert prices.asked == []


def test_a_failing_token_does_not_stop_the_rest(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW)) for i in range(3)]
    _serve(pm, monkeypatch, todo)
    point = [{"t": 1, "p": 0.5, "r": 60}]
    prices = Prices({"t1": point, "t2": point}, fail={"t0"})
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert sorted(prices.asked) == ["t0", "t1", "t2"]
    assert not _price_file(pm, 0).exists()
    assert _price_file(pm, 1).exists() and _price_file(pm, 2).exists()


def test_prices_stop_after_failures_in_a_row(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW)) for i in range(30)]
    _serve(pm, monkeypatch, todo)
    prices = Prices(fail={f"t{i}" for i in range(30)})
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 1
    assert len(prices.asked) == pm.FAILURES_IN_A_ROW == 10


def test_a_saved_token_starts_the_failure_count_again(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW)) for i in range(30)]
    _serve(pm, monkeypatch, todo)
    point = [{"t": 1, "p": 0.5, "r": 60}]
    # Nine failures, one saved, nine failures, one saved, ...
    fail = {f"t{i}" for i in range(30) if i % 10 != 9}
    prices = Prices({f"t{i}": point for i in range(30)}, fail=fail)
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 1  # 27 failed, 3 saved
    assert len(prices.asked) == 30


def test_markets_without_times_are_counted(pm, monkeypatch, caplog):
    timeless = _market(1, NOW, startDate=None, closedTime=None)
    _serve(pm, monkeypatch, [(SLUG, timeless)])
    prices = Prices()
    monkeypatch.setattr(pm, "price_history", prices)
    caplog.set_level(logging.INFO)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert prices.asked == []
    assert "1 without a start or end time" in caplog.text


class _Games:
    def __init__(self, games):
        self.games = games

    def __call__(self, path):
        return self

    def load(self, name):
        return self.games


def _events_setup(pa, monkeypatch, tmp_path, series, games, codes=None):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "teams.json").write_text("{}")
    monkeypatch.setattr(pa, "ROOT", tmp_path)
    monkeypatch.setattr(pa, "Store", _Games(games))
    monkeypatch.setattr(pa, "series_events", lambda session: series)
    monkeypatch.setattr(pa, "team_codes", lambda events, teams: codes or {})


NO_GAMES = pd.DataFrame(
    {c: pd.Series([], dtype=object) for c in ("game_id", "status", "date")}
    | {"start": pd.Series([], dtype="datetime64[ns, UTC]")}
)


def test_a_saved_open_event_is_replaced_once_settled(pm, monkeypatch, tmp_path):
    path = pm.OUT / "events" / f"{SLUG}.json.gz"
    saved = {"id": "9", "slug": SLUG, "closed": False, "endDate": _iso(NOW)}
    pm.write_json(path, saved)
    _events_setup(pm, monkeypatch, tmp_path, [{**saved, "closed": True}], NO_GAMES)
    pm.find_events(StubSession(lambda *a: AssertionError("no network")))
    assert pm.read_json(path)["closed"] is True


def _one_game(days_ago: float) -> pd.DataFrame:
    start = pd.Timestamp(NOW - timedelta(days=days_ago)).tz_convert("UTC")
    return pd.DataFrame(
        {
            "game_id": ["g1"],
            "status": ["final"],
            "start": [start],
            "date": [start.date()],
            "away_id": ["1"],
            "home_id": ["2"],
        }
    )


CODES = {"1": "bos", "2": "nyk"}


def test_an_open_event_found_by_slug_is_saved_then_replaced_once_closed(
    pm, monkeypatch, tmp_path
):
    _events_setup(pm, monkeypatch, tmp_path, [], _one_game(1), CODES)
    state = {"closed": False}

    def lookup(method, url, params):
        event = {
            "id": "5",
            "slug": params["slug"],
            "closed": state["closed"],
            "endDate": _iso(NOW),
            "markets": [_market(7, NOW, closed=state["closed"])],
        }
        return answer(body=json.dumps([event]).encode())

    session = StubSession(lookup)
    pm.find_events(session)
    (path,) = (pm.OUT / "events").glob("*.json.gz")
    assert pm.read_json(path)["closed"] is False
    # Its markets are queued for prices and trades while 1-minute points exist.
    assert [m["id"] for _, m in pm.markets(None)] == ["7"]
    assert json.loads((pm.OUT / "missing_games.json").read_text()) == []
    state["closed"] = True
    pm.find_events(session)
    assert pm.read_json(path)["closed"] is True


def test_an_old_open_event_is_not_looked_up_again(pm, monkeypatch, tmp_path):
    _events_setup(pm, monkeypatch, tmp_path, [], _one_game(100), CODES)
    day = (NOW - timedelta(days=100)).strftime("%Y-%m-%d")
    saved = {"id": "5", "slug": f"nba-nyk-bos-{day}", "closed": False}
    pm.write_json(pm.OUT / "events" / f"{saved['slug']}.json.gz", saved)
    pm.find_events(StubSession(lambda *a: AssertionError("no network")))


@pytest.mark.parametrize(
    "page",
    [
        b'{"data": [{"price": 0.5}]}',
        b"[]",
        b'{"data": [{"timestamp": "x", "price": 0.5}]}',
        b'{"data": 5}',
    ],
    ids=["KeyError", "AttributeError", "ValueError", "TypeError"],
)
def test_a_malformed_price_page_is_a_failure_not_a_crash(pm, monkeypatch, page):
    todo = [(SLUG, _market(i, NOW)) for i in range(3)]
    _serve(pm, monkeypatch, todo)
    good = json.dumps({"data": [{"timestamp": 1, "price": 0.5}]}).encode()

    def route(method, url, params):
        return answer(body=page if params["token_id"] == "t0" else good)

    assert _run(pm, monkeypatch, StubSession(route), "prices") == 0
    assert not _price_file(pm, 0).exists()
    assert _price_file(pm, 1).exists() and _price_file(pm, 2).exists()


@pytest.mark.parametrize(
    "page", [b"[]", b'{"data": 5}', b'{"data": [5]}'], ids=["list", "int", "rows"]
)
def test_a_malformed_trades_page_is_a_failure_not_a_crash(pm, monkeypatch, page):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(3)]
    _serve(pm, monkeypatch, todo)

    def route(method, url, params):
        if params["condition"] == "0x0":
            return answer(body=page)
        return _trades_page(method, url, params)

    assert _run(pm, monkeypatch, StubSession(route), "trades", "--kinds", "all") == 0
    assert len(list(pm.OUT.rglob("*.csv.gz"))) == 2


def _trade_rows(pa, i: int) -> list[dict]:
    path = pa.OUT / "trades" / SLUG / f"{i}.csv.gz"
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def test_an_empty_trades_answer_is_asked_again_while_recent(pm, monkeypatch):
    _serve(pm, monkeypatch, [(SLUG, _market(1, NOW))])
    rows = []

    def route(method, url, params):
        return answer(body=json.dumps({"data": list(rows), "pagination": {}}).encode())

    session = StubSession(route)
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert _trade_rows(pm, 1) == []
    rows.append({"timestamp": 1, "side": "BUY", "outcome_index": 0, "price": 0.5})
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert len(session.calls) == 2
    assert [r["side"] for r in _trade_rows(pm, 1)] == ["BUY"]


@pytest.mark.parametrize("days_ago", [3, 200])
def test_an_older_empty_trades_file_is_not_asked_again(pm, monkeypatch, days_ago):
    old = NOW - timedelta(days=days_ago)
    _serve(pm, monkeypatch, [(SLUG, _market(1, old))])
    path = pm.OUT / "trades" / SLUG / "1.csv.gz"
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wt", newline="") as f:
        csv.DictWriter(f, fieldnames=pm.TRADE_FIELDS).writeheader()
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert session.calls == []


# --------------------------------------------------------------------------
# Files saved while the market was open, and files that cannot be read
# --------------------------------------------------------------------------

CLOSED = NOW - timedelta(hours=1)


def _settled(i: int, kind: str = "totals") -> dict:
    return _market(i, CLOSED, kind)


def _age(path, when: datetime) -> None:
    os.utime(path, (when.timestamp(), when.timestamp()))


def _price_answer(points):
    def route(method, url, params):
        data = [{"timestamp": t, "price": 0.5} for t in points]
        return answer(body=json.dumps({"data": data}).encode())

    return route


@pytest.mark.parametrize("saved_at", ["open", "settled"])
def test_prices_saved_while_open_are_fetched_again_once_settled(
    pm, monkeypatch, saved_at
):
    _serve(pm, monkeypatch, [(SLUG, _settled(1))])
    path = _price_file(pm, 1)
    old = [{"t": 60, "p": 0.4, "r": 60}]
    pm.write_json(path, {"market": "1", "token": "t1", "history": old})
    when = CLOSED - timedelta(hours=2) if saved_at == "open" else NOW
    _age(path, when)
    session = StubSession(_price_answer([60, 120]))
    assert _run(pm, monkeypatch, session, "prices") == 0
    history = pm.read_json(path)["history"]
    if saved_at == "open":
        # The saved point stays; the later one is added.
        assert [(p["t"], p["p"]) for p in history] == [(60, 0.4), (120, 0.5)]
    else:
        assert session.calls == [] and history == old


def test_an_empty_refetch_keeps_the_prices_saved_while_open(pm, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _serve(pm, monkeypatch, [(SLUG, _settled(1))])
    path = _price_file(pm, 1)
    old = [{"t": 60, "p": 0.4, "r": 60}]
    pm.write_json(path, {"market": "1", "token": "t1", "history": old})
    _age(path, CLOSED - timedelta(hours=2))
    session = StubSession(_price_answer([]))
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert pm.read_json(path)["history"] == old
    assert "0 saved, 0 failed (0 unreadable), 1 unchanged" in caplog.text
    # Asked once: the file is marked as checked after the market closed.
    calls = len(session.calls)
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert len(session.calls) == calls


def _write_trades(pa, i: int, rows: list[dict]):
    path = pa.OUT / "trades" / SLUG / f"{i}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pa.TRADE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


def _trades_answer(n):
    def route(method, url, params):
        rows = [{"timestamp": t, "side": "BUY", "price": 0.5} for t in range(n)]
        return answer(body=json.dumps({"data": rows, "pagination": {}}).encode())

    return route


@pytest.mark.parametrize("saved_at", ["open", "settled"])
def test_trades_saved_while_open_are_fetched_again_once_settled(
    pm, monkeypatch, saved_at
):
    _serve(pm, monkeypatch, [(SLUG, _settled(1))])
    path = _write_trades(pm, 1, [{"timestamp": 0, "side": "BUY", "price": 0.5}])
    _age(path, CLOSED - timedelta(hours=2) if saved_at == "open" else NOW)
    session = StubSession(_trades_answer(3))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert len(_trade_rows(pm, 1)) == (3 if saved_at == "open" else 1)


@pytest.mark.parametrize("answered", [0, 1])
def test_a_shorter_trades_answer_keeps_the_saved_file(pm, monkeypatch, answered):
    _serve(pm, monkeypatch, [(SLUG, _settled(1))])
    rows = [{"timestamp": t, "side": "BUY", "price": 0.5} for t in range(2)]
    path = _write_trades(pm, 1, rows)
    _age(path, CLOSED - timedelta(hours=2))
    session = StubSession(_trades_answer(answered))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert len(_trade_rows(pm, 1)) == 2


CUT = gzip.compress(b"timestamp,side,outcome_index,price,size\r\n")[:-6]


def test_an_unreadable_trades_file_is_asked_again(pm, monkeypatch):
    _serve(pm, monkeypatch, [(SLUG, _settled(1))])
    path = pm.OUT / "trades" / SLUG / "1.csv.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(CUT)
    session = StubSession(_trades_answer(2))
    # One unreadable file (a failure), one saved.
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert len(_trade_rows(pm, 1)) == 2


def test_an_unreadable_price_file_is_asked_again(pm, monkeypatch):
    _serve(pm, monkeypatch, [(SLUG, _settled(1))])
    path = _price_file(pm, 1)
    path.parent.mkdir(parents=True)
    path.write_bytes(CUT)
    session = StubSession(_price_answer([60]))
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert [p["t"] for p in pm.read_json(path)["history"]] == [60]


def test_an_unreadable_saved_event_is_looked_up_again(pm, monkeypatch, tmp_path):
    _events_setup(pm, monkeypatch, tmp_path, [], _one_game(1), CODES)
    day = (NOW - timedelta(days=1)).strftime("%Y-%m-%d")
    path = pm.OUT / "events" / f"nba-bos-nyk-{day}.json.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(CUT)

    def lookup(method, url, params):
        event = {"id": "5", "slug": params["slug"], "closed": True}
        return answer(body=json.dumps([event]).encode())

    saved, failed = pm.find_events(StubSession(lookup))
    assert failed == 1
    assert pm.read_json(path)["closed"] is True


def test_an_unreadable_event_that_stays_unreadable_exits_1(pm, monkeypatch, tmp_path):
    _events_setup(pm, monkeypatch, tmp_path, [], _one_game(1), CODES)
    day = (NOW - timedelta(days=1)).strftime("%Y-%m-%d")
    path = pm.OUT / "events" / f"nba-bos-nyk-{day}.json.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(CUT)
    session = StubSession(lambda *a: answer(body=b"[]"))
    assert _run(pm, monkeypatch, session, "events") == 1


def _save_event(pa, slug: str, markets: list[dict]) -> None:
    event = {"id": slug, "slug": slug, "closed": True, "markets": markets}
    pa.write_json(pa.OUT / "events" / f"{slug}.json.gz", event)


@pytest.mark.parametrize(
    "argv", [("prices",), ("trades", "--kinds", "all")], ids=["prices", "trades"]
)
@pytest.mark.parametrize("with_good", [False, True], ids=["alone", "with a good one"])
def test_an_unreadable_event_file_is_skipped_and_counted(
    pm, monkeypatch, argv, with_good
):
    bad = pm.OUT / "events" / "nba-aaa-bbb-2026-12-01.json.gz"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(CUT)
    if with_good:
        _save_event(pm, SLUG, [_market(1, NOW, "moneyline")])

    def route(method, url, params):
        if "token_id" in params:
            return _price_answer([60])(method, url, params)
        return _trades_answer(1)(method, url, params)

    # Alone: nothing saved and one failure; with a good event: one of each.
    assert _run(pm, monkeypatch, StubSession(route), *argv) == (0 if with_good else 1)
    assert bool(list(pm.OUT.glob("*/" + SLUG + "/*"))) is with_good
