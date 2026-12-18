"""Price history from the Data API (scripts/polymarket_archive.py)."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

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
