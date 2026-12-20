"""sportsdataverse release copies (scripts/sportsdataverse_pin.py), with a
stub session: no network."""

from __future__ import annotations

import json
import sys

import pytest

from .archive_stubs import StubSession, answer, exit_code, load

PARQUET = b"PAR1" + b"\x00" * 8 + b"PAR1"


@pytest.fixture()
def sp(tmp_path, monkeypatch):
    mod = load("sportsdataverse_pin")
    monkeypatch.setattr(mod, "OUT", tmp_path / "sportsdataverse")
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys, "argv", ["sportsdataverse_pin.py"])
    return mod


def route_for(rels, download):
    """GitHub's release list (one page, then an empty one) and the asset
    downloads, answered by download(url)."""

    def route(method, url, params):
        if url.endswith("/releases"):
            body = rels if params["page"] == 1 else []
            return answer(200, json.dumps(body).encode())
        return download(url)

    return route


def asset(name):
    return {
        "name": name,
        "size": len(PARQUET),
        "updated_at": "2026-12-01T00:00:00Z",
        "browser_download_url": f"https://example.invalid/{name}",
    }


def run(sp, monkeypatch, route):
    session = StubSession(route)
    monkeypatch.setattr(sp.requests, "Session", lambda: session)
    return exit_code(sp.main), session


KEPT = [
    "espn_nba_pbp",
    "espn_nba_pbp_pre_order_2026-12",
    "nba_stats_injury_report",
    "nba_crosswalk",
    "yahoo_nba_odds",
    "espn_wnba_pbp",
    "espn_wnba_schedules",
]
DROPPED = ["wnba_stats_pbp", "espn_mbb_pbp", "espn_nbagl_pbp", "cfb_pbp", "snba_x"]


def test_the_tag_filter_keeps_nba_and_espn_wnba_tags(sp):
    rels = [{"tag_name": t, "assets": []} for t in KEPT + DROPPED]
    session = StubSession(route_for(rels, None))
    tags = [r["tag_name"] for r in sp.nba_releases(session)]
    assert tags == KEPT


def _with_downloads(sp, answer_for):
    files = [asset("a.parquet"), asset("b.parquet")]
    rels = [{"tag_name": "nba_stats_injury_report", "assets": files}]
    return route_for(rels, answer_for)


def test_downloads_that_all_fail_exit_1(sp, monkeypatch):
    code, _ = run(sp, monkeypatch, _with_downloads(sp, lambda url: answer(404)))
    assert code == 1
    manifest = sp.OUT / "manifest.json"
    assert not manifest.exists() or json.loads(manifest.read_text()) == {}


def test_a_status_outside_4xx_5xx_keeps_the_old_copy_and_counts(sp, monkeypatch):
    code, _ = run(sp, monkeypatch, _with_downloads(sp, lambda url: answer(618)))
    assert code == 1
    assert not list(sp.OUT.rglob("*.parquet"))


def test_most_downloads_saved_exit_0(sp, monkeypatch):
    def answer_for(url):
        return answer(404) if url.endswith("a.parquet") else answer(200, PARQUET)

    code, _ = run(sp, monkeypatch, _with_downloads(sp, answer_for))
    # One saved, one failed: not more failures than saves.
    assert code == 0
    assert [p.name for p in sp.OUT.rglob("*.parquet")] == ["b.parquet"]


def test_downloads_stop_after_failures_in_a_row(sp, monkeypatch):
    files = [asset(f"{i}.parquet") for i in range(30)]
    rels = [{"tag_name": "nba_stats_injury_report", "assets": files}]
    code, session = run(sp, monkeypatch, route_for(rels, lambda url: answer(429)))
    assert code == 1
    downloads = [url for _, url, _ in session.calls if "example.invalid" in url]
    assert len(downloads) == sp.FAILURES_IN_A_ROW == 10
