"""ESPN's per-play win probability, pre-game predictor and pick-center odds
for every final game since 2017-18 (the first season ESPN publishes win
probability for), kept local: ESPN's own model outputs are not republished.

    uv run python scripts/espn_winprob_archive.py [--first 2018]

The project's summary cache drops these parts to stay small, so each game's
summary is fetched once more, uncached; one file per season, resumable. New
records are added as one more gzip member through a temporary file and a
rename, so a run stopped mid-write leaves the season file as it was.

A summary whose win probability is still empty within 30 days of the game
is not saved, and the next run asks again; an older game is saved as it is.
Such a game counts as a failure while it is under 3 days old (the feed is
normally complete by the next morning), then as pending, which does not
fail the run: some games never get a feed. The run exits 1 when a season
file cannot be read (it is left untouched), or when nothing was saved and
something failed, or more failed than were saved.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
import zlib
from pathlib import Path

import pandas as pd

from nbapredicts.collect import Store
from nbapredicts.espn import ESPNClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_bytes, run_failed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_local" / "espn_winprob"
RETRY_DAYS = 30  # an empty feed this soon after the game is asked for again
FAIL_DAYS = 3  # and counts as a failure while the game is this recent
BATCH = 250  # records added to the season file at a time

log = logging.getLogger("espn_winprob_archive")


def saved_games(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with gzip.open(path, "rt") as f:
        return {json.loads(line)["game_id"] for line in f}


def append(path: Path, lines: list[str]) -> None:
    """Add lines to the season file as one more gzip member (a reader sees
    the members as one stream), replacing the file whole."""
    old = path.read_bytes() if path.exists() else b""
    atomic_write_bytes(path, old + gzip.compress("".join(lines).encode()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=2018)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    games = Store(ROOT / "data").load("games")
    games = games[(games["status"] == "final") & (games["season"] >= args.first)]
    client = ESPNClient(cache_dir=None, min_interval=0.25)
    OUT.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    recent = now - pd.Timedelta(days=RETRY_DAYS)
    fresh = now - pd.Timedelta(days=FAIL_DAYS)
    saved = failed = pending = 0
    unreadable = []
    for season, rows in games.groupby("season"):
        path = OUT / f"{season}.jsonl.gz"
        try:
            done = saved_games(path)
        except (OSError, EOFError, zlib.error, ValueError, KeyError) as err:
            log.error("%s: %s cannot be read (%s); left as it is", season, path, err)
            unreadable.append(str(season))
            continue
        todo = rows[~rows["game_id"].isin(done)]
        lines: list[str] = []
        season_saved = 0
        pairs = zip(todo["game_id"], todo["start"], strict=True)
        for i, (gid, start) in enumerate(pairs):
            try:
                s = client.get("summary", event=gid)
            except Exception as err:
                log.warning("%s: %s", gid, err)
                failed += 1
                continue
            record = {
                "game_id": gid,
                "winprobability": [
                    {
                        "play_id": w.get("playId"),
                        "home": w.get("homeWinPercentage"),
                        "tie": w.get("tiePercentage"),
                    }
                    for w in s.get("winprobability") or []
                ],
                "predictor": s.get("predictor"),
                "pickcenter": s.get("pickcenter"),
            }
            if not record["winprobability"] and start >= recent:
                log.warning("%s: no win probability yet; asked again next run", gid)
                if start >= fresh:
                    failed += 1
                else:
                    pending += 1
                continue
            lines.append(json.dumps(record) + "\n")
            if len(lines) == BATCH:
                append(path, lines)
                season_saved += len(lines)
                lines = []
                log.info("%s: %d of %d games", season, i + 1, len(todo))
        if lines:
            append(path, lines)
            season_saved += len(lines)
        saved += season_saved
        log.info("%s: %d saved of %d to fetch", season, season_saved, len(todo))
    if unreadable:
        log.error("season files that cannot be read: %s", ", ".join(unreadable))
    log.info("done: %d saved, %d failed, %d pending", saved, failed, pending)
    if unreadable or run_failed(saved, failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
