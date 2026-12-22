"""The official injury report's history, rebuilt at each run.

Past games' availability comes from each day's last official report
published by 6:30 PM ET (``injuries.REPORT_CUTOFF``). It is the league's
data, so it is not stored in the repo but rebuilt at each run from
sportsdataverse's free parsed copy of every version of the report
(github.com/sportsdataverse/sportsdataverse-data, release
``nba_stats_injury_report``). With every version, each day's pick is the
one closest to the cutoff. The copy runs a day or two behind, so recent
game days it lacks come straight from the league's PDFs.

A history that covers too few game days stops the run, rather than letting
it train as if every player had been available.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from .archive_io import USER_AGENT
from .collect import EASTERN, current_season
from .injuries import REPORT_CUTOFF

log = logging.getLogger(__name__)

RELEASE_FILE = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "nba_stats_injury_report/injury_report_{season}.parquet"
)
FIRST_SEASON = 2019  # the copy starts 2018-12-17
FIRST_DAY = "2018-12-17"
# The copy's report_datetime is when each version went up: the file named
# 05PM prints "as of 05:30 PM" and the CDN's Last-Modified for it is 5:30 PM
# ET (checked 2019-2026); from 2025-12-21 names carry the minutes.
COLUMNS = (
    "team",
    "player",
    "status",
    "reason",
    "game_date",
    "day",
    "published",
    "season",
)
MIN_COVERAGE = 0.9  # share of past game days that must have a report
RECENT_DAYS = 4  # game days this recent come from the league's own files


def daily_reports(release: pd.DataFrame) -> pd.DataFrame:
    """Each day's last version published by the cutoff, one row per listing."""
    rel = release[release["report_player_name"].notna()].copy()
    if rel.empty:
        return pd.DataFrame(columns=list(COLUMNS))
    published = pd.to_datetime(rel["report_datetime"])
    rel["published_ts"] = published
    rel["day"] = published.dt.strftime("%Y-%m-%d")
    minutes = published.dt.hour * 60 + published.dt.minute
    rel = rel[minutes <= REPORT_CUTOFF[0] * 60 + REPORT_CUTOFF[1]]
    last = rel.groupby("day")["published_ts"].transform("max")
    rel = rel[rel["published_ts"] == last]
    return pd.DataFrame(
        {
            "team": rel["team"],
            "player": rel["report_player_name"],
            "status": rel["current_status"],
            "reason": rel["reason"],
            "game_date": pd.to_datetime(rel["game_date"]).dt.strftime("%Y-%m-%d"),
            "day": rel["day"],
            "published": rel["published_ts"].dt.strftime("%Y-%m-%d %H:%M"),
            "season": rel["season"].astype(int),
        }
    ).reset_index(drop=True)


def injury_history(
    games: pd.DataFrame,
    now: pd.Timestamp,
    release: pd.DataFrame,
    fetch_day: Callable[[str], pd.DataFrame],
    first_day: str = FIRST_DAY,
) -> pd.DataFrame:
    """The copy's daily reports, plus recent game days it lacks (fetched with
    ``fetch_day``; today's is the latest report so far); raises if too few
    game days have a report."""
    history = daily_reports(release)
    game_days = _game_days(games, now, first_day)
    # The copy stops at its last refresh, so for the last few game days the
    # league's own cutoff report replaces it; the copy stands in when the
    # league has nothing for a day.
    fetched = {}
    for day in game_days[-RECENT_DAYS:]:
        rows = fetch_day(day)
        if not rows.empty:
            fetched[day] = rows
    if fetched:
        history = pd.concat(
            [history[~history["day"].isin(fetched)], *fetched.values()],
            ignore_index=True,
        )
        log.info("injury history: %d recent days from the league", len(fetched))
    covered = set(history["day"])
    share = sum(d in covered for d in game_days) / max(len(game_days), 1)
    if share < MIN_COVERAGE:
        raise RuntimeError(
            f"injury history covers {share:.0%} of {len(game_days)} game days "
            f"since {first_day}; refusing to train without it"
        )
    log.info(
        "injury history: %d rows, %d days, %.1f%% of game days",
        len(history),
        len(covered),
        100 * share,
    )
    return history[list(COLUMNS)]


def _game_days(games: pd.DataFrame, now: pd.Timestamp, first_day: str) -> list[str]:
    """Days (ET, ``YYYY-MM-DD``) from ``first_day`` to today with a final game."""
    today = now.tz_convert(EASTERN).date()
    return sorted(
        str(d)
        for d in games.loc[games["status"] == "final", "date"].unique()
        if date.fromisoformat(first_day) <= d <= today
    )


def missing_recent_days(
    history: pd.DataFrame,
    games: pd.DataFrame,
    now: pd.Timestamp,
    first_day: str = FIRST_DAY,
) -> list[str]:
    """The last ``RECENT_DAYS`` game days that have no report in ``history``.

    ``injury_history`` checks coverage over every game day since
    ``first_day``, so losing the newest few barely moves that share; on those
    days every player counts as available.
    """
    covered = set(history["day"])
    recent = _game_days(games, now, first_day)[-RECENT_DAYS:]
    return [d for d in recent if d not in covered]


def load_release(
    cache_dir: Path, last_season: int, max_age_hours: float = 6.0
) -> pd.DataFrame:
    """Every season file of the copy, downloaded when older than
    ``max_age_hours`` (past seasons are kept once downloaded)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    frames = []
    for season in range(FIRST_SEASON, last_season + 1):
        path = cache_dir / f"injury_report_{season}.parquet"
        stale = not path.exists() or (
            season >= last_season - 1
            and time.time() - path.stat().st_mtime > max_age_hours * 3600
        )
        if stale:
            try:
                resp = session.get(RELEASE_FILE.format(season=season), timeout=120)
                if resp.status_code == 404 and season == last_season:
                    continue  # the new season's file is not out yet
                resp.raise_for_status()
                # A CDN error page can come with status 200; a parquet file
                # starts and ends with the magic bytes PAR1.
                if not (resp.content[:4] == resp.content[-4:] == b"PAR1"):
                    raise RuntimeError(
                        f"injury report release {season}: the download is not "
                        f"a parquet file (starts {resp.content[:40]!r})"
                    )
            except (requests.RequestException, RuntimeError) as err:
                if not path.exists():
                    raise
                message = (
                    f"injury report release {season}: download failed, using "
                    f"the cached file ({err})"
                )
                log.warning(message)
                print(f"::warning::{message}", flush=True)
            else:
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(resp.content)
                tmp.rename(path)
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def league_fetcher(teams: dict) -> Callable[[str], pd.DataFrame]:
    """A day's cutoff report straight from the league's PDFs."""
    from .backfill import report_by_cutoff
    from .injuries import parse_report, report_time

    names = [t["name"] for t in teams.values()]

    def fetch(day: str) -> pd.DataFrame:
        found = report_by_cutoff(day)
        if found is None:
            log.warning("injury history: no league report for %s", day)
            return pd.DataFrame(columns=list(COLUMNS))
        url, pdf = found
        raw = parse_report(pdf, names)
        published = report_time(url)
        season = current_season(date.fromisoformat(day))
        return raw.reindex(
            columns=["team", "player", "status", "reason", "game_date"]
        ).assign(day=day, published=published.strftime("%Y-%m-%d %H:%M"), season=season)

    return fetch


def load_history(
    root: Path, games: pd.DataFrame, teams: dict, now: pd.Timestamp
) -> pd.DataFrame:
    """What the daily run, the backfill and the backtest use."""
    last_season = int(games["season"].max())
    release = load_release(root / "cache.nosync" / "injury_release", last_season)
    return injury_history(games, now, release, league_fetcher(teams))
