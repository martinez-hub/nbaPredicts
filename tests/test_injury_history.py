from __future__ import annotations

import pandas as pd
import pytest

from nbapredicts import injury_history as ih


def release(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Rows of (version time, player, status), all for one team's game that day."""
    return pd.DataFrame(
        {
            "report_datetime": pd.to_datetime([r[0] for r in rows]),
            "team": "Boston Celtics",
            "report_player_name": [r[1] for r in rows],
            "current_status": [r[2] for r in rows],
            "reason": "Injury/Illness - Left Ankle; Sprain",
            "game_date": [r[0][:10] for r in rows],
            "season": 2024,
        }
    )


def test_each_day_keeps_its_last_version_by_the_cutoff():
    rel = release(
        [
            # Hourly era: the file named 06PM is as of, and went up at, 6:30.
            ("2024-01-15 17:30", "Doe, Jon", "Questionable"),
            ("2024-01-15 18:30", "Doe, Jon", "Out"),  # the 06PM file: kept
            ("2024-01-15 19:30", "Doe, Jon", "Available"),  # 07PM: too late
            # 15-minute era: names match the times.
            ("2026-01-15 18:30", "Roe, Al", "Doubtful"),  # kept
            ("2026-01-15 18:45", "Roe, Al", "Out"),  # after 6:30 PM
            ("2026-01-15 18:30", None, "NOT YET SUBMITTED"),  # no player
        ]
    )
    out = ih.daily_reports(rel).sort_values("day").reset_index(drop=True)
    assert out["day"].tolist() == ["2024-01-15", "2026-01-15"]
    assert out["status"].tolist() == ["Out", "Doubtful"]
    # Published is when the report went up (its printed as-of time; the CDN's
    # Last-Modified agrees within seconds), not the hour in the file name.
    assert out["published"].tolist() == ["2024-01-15 18:30", "2026-01-15 18:30"]
    assert list(out.columns) == list(ih.COLUMNS)


def games_on(days: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.to_datetime(days).date, "status": "final", "game_id": days}
    )


def test_recent_days_come_from_the_league_when_it_has_them():
    # The copy stops at its last refresh: its 09:00 version of Jan 13 is all
    # it has, and Jan 14 is missing. The league has both days' 6:30 PM files.
    rel = release(
        [
            ("2026-01-10 18:30", "Old, Ray", "Out"),
            ("2026-01-13 09:00", "Roe, Al", "Questionable"),
        ]
    )
    games = games_on(["2026-01-10", "2026-01-13", "2026-01-14"])
    asked = []

    def fetch(day: str) -> pd.DataFrame:
        asked.append(day)
        return ih.daily_reports(release([(f"{day} 18:30", "Roe, Al", "Out")]))

    out = ih.injury_history(
        games, pd.Timestamp("2026-01-15T03:00Z"), rel, fetch, first_day="2026-01-01"
    )
    assert asked == ["2026-01-10", "2026-01-13", "2026-01-14"]
    by_day = out.set_index("day")
    assert by_day.loc["2026-01-13", "status"] == "Out"
    assert by_day.loc["2026-01-13", "published"] == "2026-01-13 18:30"
    assert sorted(out["day"].unique()) == ["2026-01-10", "2026-01-13", "2026-01-14"]


def test_the_copy_stands_in_when_the_league_has_nothing():
    rel = release([("2026-01-13 18:30", "Roe, Al", "Doubtful")])
    out = ih.injury_history(
        games_on(["2026-01-13"]),
        pd.Timestamp("2026-01-14T03:00Z"),
        rel,
        lambda day: pd.DataFrame(columns=list(ih.COLUMNS)),
        first_day="2026-01-01",
    )
    assert out["status"].tolist() == ["Doubtful"]


def test_a_short_history_stops_the_run():
    rel = release([("2026-01-10 18:30", "Roe, Al", "Out")])
    games = games_on([f"2026-01-{d:02d}" for d in range(2, 12)])
    with pytest.raises(RuntimeError, match="injury history"):
        ih.injury_history(
            games,
            pd.Timestamp("2026-01-12T03:00Z"),
            rel,
            lambda day: pd.DataFrame(columns=ih.COLUMNS),
            first_day="2026-01-01",
        )


def test_recent_game_days_without_a_report_are_listed():
    # The copy covers all but the two newest game days and the league has
    # nothing for them: the share over the whole span still passes.
    days = [f"2026-01-{d:02d}" for d in range(1, 31)]
    rel = release([(f"{d} 18:30", "Roe, Al", "Out") for d in days[:-2]])
    games = games_on(days)
    now = pd.Timestamp("2026-01-31T15:00Z")
    out = ih.injury_history(
        games,
        now,
        rel,
        lambda day: pd.DataFrame(columns=list(ih.COLUMNS)),
        first_day="2026-01-01",
    )
    assert ih.missing_recent_days(out, games, now, first_day="2026-01-01") == days[-2:]
    full = ih.daily_reports(release([(f"{d} 18:30", "Roe, Al", "Out") for d in days]))
    assert ih.missing_recent_days(full, games, now, first_day="2026-01-01") == []


def test_a_report_search_logs_one_warning_for_its_failed_requests(monkeypatch, caplog):
    import logging

    import requests

    from nbapredicts import backfill

    class Down:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def get(self, url: str, timeout: float):
            raise requests.ConnectionError("network unreachable")

    monkeypatch.setattr(backfill.requests, "Session", Down)
    with caplog.at_level(logging.WARNING, logger="nbapredicts.backfill"):
        assert backfill.report_by_cutoff("2026-01-14") is None
    warnings = [r for r in caplog.records if r.name == "nbapredicts.backfill"]
    assert len(warnings) == 1
    assert "2026-01-14" in warnings[0].getMessage()


class _Download:
    def __init__(self, content: bytes, status: int = 200) -> None:
        self.status_code = status
        self.content = content

    def raise_for_status(self) -> None:
        import requests

        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")


def _serve(monkeypatch, answer) -> None:
    """Every download answers ``answer``: bytes with status 200, an HTTP
    status code, or an exception to raise."""

    class Session:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def get(self, url: str, timeout: float) -> _Download:
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, int):
                return _Download(b"", answer)
            return _Download(answer)

    monkeypatch.setattr(ih.requests, "Session", Session)


def test_a_download_that_is_not_parquet_is_not_cached(tmp_path, monkeypatch):
    _serve(monkeypatch, b"<!DOCTYPE html><html><body>Bad gateway</body></html>")
    with pytest.raises(Exception) as err:
        ih.load_release(tmp_path, ih.FIRST_SEASON)
    assert list(tmp_path.iterdir()) == []
    assert "not a parquet file" in str(err.value)


def test_a_parquet_download_is_cached_and_read(tmp_path, monkeypatch):
    import io

    buf = io.BytesIO()
    pd.DataFrame({"x": [1, 2]}).to_parquet(buf)
    _serve(monkeypatch, buf.getvalue())
    out = ih.load_release(tmp_path, ih.FIRST_SEASON)
    assert out["x"].tolist() == [1, 2]
    assert [p.name for p in tmp_path.iterdir()] == [
        f"injury_report_{ih.FIRST_SEASON}.parquet"
    ]


def _cached_release(cache) -> tuple:
    """A good cached file for ``FIRST_SEASON``, old enough to be refetched."""
    import io
    import os
    import time

    buf = io.BytesIO()
    pd.DataFrame({"x": [1, 2]}).to_parquet(buf)
    path = cache / f"injury_report_{ih.FIRST_SEASON}.parquet"
    path.write_bytes(buf.getvalue())
    old = time.time() - 86400
    os.utime(path, (old, old))
    return path, buf.getvalue()


@pytest.mark.parametrize("answer", ["html", "http 503", "connection error"])
def test_a_failed_download_keeps_the_cached_release(
    tmp_path, monkeypatch, capsys, answer
):
    import requests

    path, content = _cached_release(tmp_path)
    _serve(
        monkeypatch,
        {
            "html": b"<!DOCTYPE html><html><body>Bad gateway</body></html>",
            "http 503": 503,
            "connection error": requests.ConnectionError("unreachable"),
        }[answer],
    )
    out = ih.load_release(tmp_path, ih.FIRST_SEASON)
    assert out["x"].tolist() == [1, 2]
    assert path.read_bytes() == content
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    assert "::warning::" in capsys.readouterr().out


def test_a_failed_download_without_a_cached_release_raises(tmp_path, monkeypatch):
    import requests

    _serve(monkeypatch, requests.ConnectionError("unreachable"))
    with pytest.raises(requests.ConnectionError):
        ih.load_release(tmp_path, ih.FIRST_SEASON)
    assert list(tmp_path.iterdir()) == []


class _Answer:
    def __init__(self, status: int, content: bytes = b"") -> None:
        self.status_code, self.content = status, content


def _report_cdn(monkeypatch, answer) -> list[str]:
    """The league's CDN answering ``answer(url)`` (a response, or raises)."""
    from nbapredicts import backfill

    asked: list[str] = []

    class Session:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def get(self, url: str, timeout: float):
            asked.append(url)
            return answer(url, len(asked))

    monkeypatch.setattr(backfill.requests, "Session", Session)
    return asked


def _candidates() -> int:
    from nbapredicts.injuries import REPORT_CUTOFF

    return (REPORT_CUTOFF[0] * 60 + REPORT_CUTOFF[1]) // 15 + 1


def test_a_report_search_stops_after_a_few_connection_errors(monkeypatch, caplog):
    import logging

    import requests

    from nbapredicts import backfill

    def down(url, n):
        raise requests.ConnectionError("network unreachable")

    asked = _report_cdn(monkeypatch, down)
    with caplog.at_level(logging.WARNING, logger="nbapredicts.backfill"):
        assert backfill.report_by_cutoff("2026-01-14") is None
    assert len(asked) == backfill.MAX_CONNECTION_ERRORS < _candidates()
    assert len([r for r in caplog.records if r.name == "nbapredicts.backfill"]) == 1


def test_a_report_search_goes_on_after_an_answer_between_errors(monkeypatch):
    import requests

    from nbapredicts import backfill

    def flaky(url, n):
        if n % 2:  # every other request fails
            raise requests.Timeout("read timed out")
        if n == 8:
            return _Answer(200, b"%PDF-1.7 report")
        return _Answer(403)

    asked = _report_cdn(monkeypatch, flaky)
    found = backfill.report_by_cutoff("2026-01-14")
    assert found is not None and found[1].startswith(b"%PDF")
    assert len(asked) == 8


def test_a_report_search_counts_unexpected_answers(monkeypatch, caplog):
    import logging

    from nbapredicts import backfill

    def odd(url, n):
        # 403 is the CDN's answer for a file that does not exist.
        return {1: _Answer(500), 2: _Answer(200, b"<html>")}.get(n, _Answer(403))

    _report_cdn(monkeypatch, odd)
    with caplog.at_level(logging.WARNING, logger="nbapredicts.backfill"):
        assert backfill.report_by_cutoff("2026-01-14") is None
    warnings = [r for r in caplog.records if r.name == "nbapredicts.backfill"]
    assert len(warnings) == 1
    assert f"2 of {_candidates()}" in warnings[0].getMessage()


def test_a_report_search_with_only_missing_files_is_quiet(monkeypatch, caplog):
    import logging

    from nbapredicts import backfill

    def cdn(url, n):
        if url.endswith("_05_45PM.pdf"):
            return _Answer(200, b"%PDF-1.7 report")
        return _Answer(404 if n % 2 else 403)

    _report_cdn(monkeypatch, cdn)
    with caplog.at_level(logging.WARNING, logger="nbapredicts.backfill"):
        found = backfill.report_by_cutoff("2026-01-14")
    assert found is not None and found[0].endswith("_05_45PM.pdf")
    assert [r for r in caplog.records if r.name == "nbapredicts.backfill"] == []


def test_a_league_report_day_gets_the_season_it_belongs_to(monkeypatch):
    from datetime import date

    from nbapredicts import backfill, injuries
    from nbapredicts.collect import current_season

    url = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}_05_30PM.pdf"
    monkeypatch.setattr(
        backfill, "report_by_cutoff", lambda day: (url.format(day), b"")
    )
    monkeypatch.setattr(
        injuries,
        "parse_report",
        lambda pdf, names: pd.DataFrame({"team": ["Boston Celtics"], "player": ["A"]}),
    )
    fetch = ih.league_fetcher({"2": {"name": "Boston Celtics"}})
    for month in range(1, 13):
        day = f"2026-{month:02d}-15"
        want = 2027 if month >= 8 else 2026  # seasons tip off in October
        assert fetch(day)["season"].tolist() == [want]
        assert current_season(date(2026, month, 15)) == want
