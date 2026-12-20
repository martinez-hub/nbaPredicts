"""Price history from the Data API (scripts/polymarket_archive.py)."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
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


@pytest.fixture()
def pm(pa, tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "OUT", tmp_path / "polymarket")
    pa.OUT.mkdir()
    monkeypatch.setattr(pa.time, "sleep", lambda seconds: None)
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
    monkeypatch.setattr(pm, "markets", lambda kinds: todo)
    session = StubSession(lambda method, url, params: answer(410))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 1
    assert len(session.calls) == 3
    assert not list(pm.OUT.rglob("*.csv.gz"))


@pytest.mark.parametrize(
    "argv", [("prices",), ("trades", "--kinds", "all")], ids=["prices", "trades"]
)
def test_a_refusal_stops_the_run_with_exit_2(pm, monkeypatch, argv):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(3)]
    monkeypatch.setattr(pm, "markets", lambda kinds: todo)
    session = StubSession(lambda method, url, params: answer(403))
    assert _run(pm, monkeypatch, session, *argv) == 2
    assert len(session.calls) == 1


def test_trades_with_most_saved_exit_0(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(3)]
    monkeypatch.setattr(pm, "markets", lambda kinds: todo)
    session = StubSession(_trades_page)
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 0
    assert len(list(pm.OUT.rglob("*.csv.gz"))) == 2


def test_trades_stop_after_failures_in_a_row(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW, "moneyline")) for i in range(30)]
    monkeypatch.setattr(pm, "markets", lambda kinds: todo)
    session = StubSession(lambda method, url, params: answer(410))
    assert _run(pm, monkeypatch, session, "trades", "--kinds", "all") == 1
    assert len(session.calls) < 30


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
    monkeypatch.setattr(pm, "markets", lambda kinds: [(SLUG, _market(1, NOW))])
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
    monkeypatch.setattr(pm, "markets", lambda kinds: [(SLUG, _market(1, old))])
    pm.write_json(_price_file(pm, 1), {"market": "1", "token": "t1", "history": []})
    prices = Prices()
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 0
    assert prices.asked == []


def test_a_failing_token_does_not_stop_the_rest(pm, monkeypatch):
    todo = [(SLUG, _market(i, NOW)) for i in range(3)]
    monkeypatch.setattr(pm, "markets", lambda kinds: todo)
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
    monkeypatch.setattr(pm, "markets", lambda kinds: todo)
    prices = Prices(fail={f"t{i}" for i in range(30)})
    monkeypatch.setattr(pm, "price_history", prices)
    session = StubSession(lambda *a: AssertionError("no network"))
    assert _run(pm, monkeypatch, session, "prices") == 1
    assert len(prices.asked) < 30


def test_markets_without_times_are_counted(pm, monkeypatch, caplog):
    timeless = _market(1, NOW, startDate=None, closedTime=None)
    monkeypatch.setattr(pm, "markets", lambda kinds: [(SLUG, timeless)])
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


def test_an_open_event_found_by_slug_is_not_saved(pm, monkeypatch, tmp_path):
    start = pd.Timestamp(NOW - timedelta(days=1)).tz_convert("UTC")
    games = pd.DataFrame(
        {
            "game_id": ["g1"],
            "status": ["final"],
            "start": [start],
            "date": [start.date()],
            "away_id": ["1"],
            "home_id": ["2"],
        }
    )
    _events_setup(pm, monkeypatch, tmp_path, [], games, {"1": "bos", "2": "nyk"})

    def lookup(method, url, params):
        event = {"id": "5", "slug": params["slug"], "closed": False}
        return answer(body=json.dumps([event]).encode())

    pm.find_events(StubSession(lookup))
    assert not list((pm.OUT / "events").glob("*.json.gz"))
    assert json.loads((pm.OUT / "missing_games.json").read_text()) == []
