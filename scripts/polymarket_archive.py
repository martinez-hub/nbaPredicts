"""Archive Polymarket's NBA game prices and trades, kept local.

Polymarket's prices carry timestamps and are free from 2024-25. Its Data API
keeps 1-minute points for only about a week (5-minute for about two months),
so the history is archived while it is served. Files written before
2026-12-11 have 1-minute points for the whole window; later files have
5-minute points for any part of a window older than the 1-minute horizon
(each point records its width).

Research only: nothing here trades. Everything stays in data_local/ (never
the repo or the site), requests go one at a time with a plain client name,
and a refusal stops the run rather than being worked around.

    uv run python scripts/polymarket_archive.py events   # find the games
    uv run python scripts/polymarket_archive.py prices   # 1- and 5-minute prices
    uv run python scripts/polymarket_archive.py trades   # moneyline trades

Each step skips what is already on disk, so a stopped run resumes. Some
saved files are fetched again while the game is recent: an event saved
before it settled (so its markets are archived while their 1-minute points
are served; the settled copy replaces it), a price or trades file saved
before its market closed (new price points are added to the saved ones;
trades are replaced only by a list at least as long), a price history with
no points, a trades file with no trades (once, the next day), and a file
that cannot be read (counted as a failure).
prices and trades count what they saved and what failed, and exit 1 when
something failed and nothing was saved, when more failed than were saved,
or when 10 items in a row failed (they stop there).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import os
import re
import sys
import time
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from nbapredicts.collect import Store

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_text, retry_after, run_failed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_local" / "polymarket"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
NBA_SERIES = 10345  # Polymarket's NBA game series; it starts with 2025-26
FIRST_DAY = "2024-04-01"  # the first NBA game markets (2024 playoffs)
GAME_SLUG = re.compile(r"^nba-([a-z]{3})-([a-z]{3})-(\d{4}-\d{2}-\d{2})$")
PAUSE = 0.25  # seconds between requests: about 4 a second, far under the limits
USER_AGENT = "research-client/1.0"
TRADE_FIELDS = ["timestamp", "side", "outcome_index", "price", "size"]
FAILURES_IN_A_ROW = 10  # the API is down or refusing us: stop, don't wait out each
RECHECK = timedelta(days=60)  # how long the Data API keeps 5-minute points
# An empty trades answer can be a passing fault of the API, so it is asked once
# more by the next day's run. Most prop markets never trade, so a longer window
# would ask tens of thousands of markets again on every run.
TRADES_RECHECK = timedelta(hours=36)
EMPTY_FILE_BYTES = 256  # a saved price history or trades file with none is smaller
# What a failed or malformed answer raises for one token or market: it counts
# as failed and the run goes on (Refused, a RuntimeError, is handled first).
ITEM_ERRORS = (
    RuntimeError,
    requests.RequestException,
    KeyError,
    ValueError,
    TypeError,
    AttributeError,
)

log = logging.getLogger("polymarket_archive")


class Refused(RuntimeError):
    """The server refused us; the run stops instead of working around it."""


def request(
    session: requests.Session, method: str, url: str, pause: float = PAUSE, **kwargs
) -> object:
    for attempt in range(6):
        time.sleep(pause)
        try:
            resp = session.request(method, url, timeout=60, **kwargs)
        except requests.RequestException as err:
            log.warning("%s: %s (retry %d)", url, err, attempt + 1)
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code in (401, 403, 451):
            raise Refused(f"{resp.status_code} from {resp.url}")
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = retry_after(resp, 10 * (attempt + 1))
            log.warning("%s: %d, waiting %.0f s", url, resp.status_code, wait)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"{url} kept failing")


def get(session: requests.Session, url: str, **params) -> object:
    return request(session, "GET", url, params=params)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f)
    tmp.rename(path)


def read_json(path: Path) -> object:
    with gzip.open(path, "rt") as f:
        return json.load(f)


# What reading a cut-off or corrupt gzip file raises.
UNREADABLE = (OSError, EOFError, ValueError, zlib.error)


def _read_or_none(path: Path) -> object | None:
    """The file's JSON, or None when it cannot be read."""
    try:
        return read_json(path)
    except UNREADABLE as err:
        log.warning("%s: cannot be read (%s); fetched again", path, err)
        return None


def _saved_closed(path: Path) -> bool | None:
    """Whether a saved event is settled; None when it cannot be read."""
    event = _read_or_none(path)
    return bool(event.get("closed")) if isinstance(event, dict) else None


# --------------------------------------------------------------------------
# Events: one per game
# --------------------------------------------------------------------------


EVENTS_PAGE = 100


def series_events(session: requests.Session) -> list[dict]:
    """Settled game events in Polymarket's NBA series (2025-26 on).

    The endpoint refuses offsets past 2,000 (422), so the pages are keyed
    on startDate: each request starts one second before the last startDate
    seen, and events already seen are dropped.
    Events are created in bursts that share a startDate, hence the overlap.
    """
    out: list[dict] = []
    seen: set[str] = set()
    since: str | None = None
    while True:
        params = {
            "series_id": NBA_SERIES,
            "closed": "true",
            "order": "startDate",
            "ascending": "true",
            "limit": EVENTS_PAGE,
        }
        if since:
            params["start_date_min"] = since
        page = get(session, f"{GAMMA}/events", **params)
        new = [e for e in page if e["id"] not in seen]
        if not new and len(page) == EVENTS_PAGE:
            raise RuntimeError(f"events: a full page from {since} had nothing new")
        seen.update(e["id"] for e in new)
        out += [e for e in new if GAME_SLUG.match(e.get("slug", ""))]
        if len(page) < EVENTS_PAGE:
            return out
        last = _time(page[-1].get("startDate"))
        if last is None:
            raise RuntimeError(f"events: {page[-1]['id']} has no startDate")
        since = (last - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")


def team_codes(events: list[dict], teams: dict) -> dict[str, str]:
    """Our team id -> Polymarket's slug code, learned from titled events
    ("Knicks vs. Celtics" is nba-nyk-bos-...: away first)."""
    by_short = {t["short"]: tid for tid, t in teams.items()}
    codes: dict[str, str] = {}
    for e in events:
        m = GAME_SLUG.match(e["slug"])
        names = [s.strip() for s in e.get("title", "").split(" vs. ")]
        if m and len(names) == 2 and all(n in by_short for n in names):
            codes.setdefault(by_short[names[0]], m.group(1))
            codes.setdefault(by_short[names[1]], m.group(2))
    return codes


def slug_candidates(away: str, home: str, game: pd.Series) -> list[str]:
    utc_day = game["start"].strftime("%Y-%m-%d")
    days = dict.fromkeys([str(game["date"]), utc_day])
    return [f"nba-{a}-{h}-{d}" for d in days for a, h in ((away, home), (home, away))]


def find_events(session: requests.Session) -> tuple[int, int]:
    """Save the game events not on disk yet. Returns (written, unreadable
    saved copies)."""
    teams = json.loads((ROOT / "data" / "teams.json").read_text())
    events = series_events(session)
    log.info("series %d: %d settled game events", NBA_SERIES, len(events))
    codes = team_codes(events, teams)
    if len(codes) < 30:
        log.warning("learned codes for %d teams only: %s", len(codes), codes)
    # A copy saved before its market settled has no closedTime and the
    # pre-settlement prices; a settled copy replaces it, from the series when
    # it lists the event, else from a lookup by slug while the game is recent.
    recent = datetime.now(UTC) - RECHECK
    replaced = written = unreadable = 0
    compared: set[str] = set()
    for e in events:
        path = OUT / "events" / f"{e['slug']}.json.gz"
        if path.exists():
            end = _time(e.get("endDate"))
            if not e.get("closed") or end is None or end < recent:
                continue
            compared.add(e["slug"])
            closed = _saved_closed(path)
            if closed:
                continue
            unreadable += closed is None
            replaced += 1
        write_json(path, e)
        written += 1
    # Before the series existed: look each game up by its slug.
    games = Store(ROOT / "data").load("games")
    games = games[(games["status"] == "final") & (games["start"] >= FIRST_DAY)]
    known = {p.name.removesuffix(".json.gz") for p in (OUT / "events").glob("*.gz")}
    # Games already found missing stay missing once they are a few days old
    # (Polymarket lists games ahead): don't look them up again every day.
    missing_path = OUT / "missing_games.json"
    was_missing = (
        set(json.loads(missing_path.read_text())) if missing_path.exists() else set()
    )
    settled = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)
    missing = []
    unsettled = 0
    for _, g in games.sort_values("start").iterrows():
        if g["game_id"] in was_missing and g["start"] < settled:
            missing.append(g["game_id"])
            continue
        away, home = codes.get(g["away_id"]), codes.get(g["home_id"])
        if not away or not home:
            continue
        cands = slug_candidates(away, home, g)
        saved = next((c for c in cands if c in known), None)
        if saved:
            path = OUT / "events" / f"{saved}.json.gz"
            if saved in compared or g["start"] < recent:
                continue
            closed = _saved_closed(path)
            if closed:
                continue
            unreadable += closed is None
            hits = get(session, f"{GAMMA}/events", slug=saved)
            # Any copy replaces one that cannot be read.
            if hits and (closed is None or hits[0].get("closed")):
                write_json(path, hits[0])
                replaced += 1
                written += 1
            else:
                unsettled += 1
            continue
        found = None
        for slug in cands:
            hits = get(session, f"{GAMMA}/events", slug=slug)
            if hits:
                found = hits[0]
                break
        if found:
            # Saved even before it settles, so its markets get price and trade
            # jobs while their 1-minute points are still served.
            write_json(OUT / "events" / f"{found['slug']}.json.gz", found)
            written += 1
            known.add(found["slug"])
            unsettled += not found.get("closed")
        else:
            missing.append(g["game_id"])
    log.info(
        "%d events on disk; %d games with no event; %d not settled yet; "
        "%d saved copies replaced; %d could not be read",
        len(known),
        len(missing),
        unsettled,
        replaced,
        unreadable,
    )
    atomic_write_text(missing_path, json.dumps(missing))
    return written, unreadable


def markets(
    kinds: set[str] | None, skipped: list[Path] | None = None
) -> list[tuple[str, dict]]:
    """(slug, market) for every market of the kinds in the saved events. An
    event file that cannot be read is left out and added to skipped."""
    out = []
    for path in sorted((OUT / "events").glob("*.json.gz")):
        try:
            event = read_json(path)
        except UNREADABLE as err:
            event = None
            log.warning("%s: cannot be read (%s); its markets are skipped", path, err)
        if not isinstance(event, dict) or "slug" not in event:
            if skipped is not None:
                skipped.append(path)
            continue
        for m in event.get("markets", []):
            kind = m.get("sportsMarketType") or "moneyline"
            if kinds is None or kind in kinds:
                out.append((event["slug"], m))
    # Moneylines first, then the other market types.
    out.sort(key=lambda sm: (sm[1].get("sportsMarketType") != "moneyline", sm[0]))
    return out


# --------------------------------------------------------------------------
# Prices and trades
# --------------------------------------------------------------------------


def _time(text: str | None) -> datetime | None:
    if not text:
        return None
    return pd.Timestamp(text).tz_convert(UTC).to_pydatetime()


# Price history comes from the Data API's /v2/prices-history (the CLOB's
# GET /prices-history and POST /batch-prices-history answer 410 Gone): one
# token per request, a start/end window of at most 15 days, up to 10,000
# points a page. It keeps 1-minute points for about a week and 5-minute
# points for about two months.
PRICES = f"{DATA}/v2/prices-history"
FINE, COARSE = 60, 300  # bucket widths in seconds
FINE_SPAN = timedelta(days=6)  # 8,640 one-minute points: one page
COARSE_SPAN = timedelta(days=14)  # 4,032 five-minute points: one page
PRICE_PAUSE = 0.1  # about 5 a second with latency; the limit is 20 a second


def _series(session: requests.Session, token: str, start, end, bucket: int) -> list:
    """Every page of one token's points over [start, end)."""
    params = {
        "token_id": token,
        "start": int(start.timestamp()),
        "end": int(end.timestamp()),
        "bucket_seconds": bucket,
        "limit": 10000,
    }
    out, cursor = [], None
    while True:
        page = request(
            session,
            "GET",
            PRICES,
            params={**params, "cursor": cursor} if cursor else params,
            pause=PRICE_PAUSE,
        )
        out += page.get("data") or []
        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return out


def price_history(session: requests.Session, token: str, start, end) -> list[dict]:
    """One token's prices over the market's window: 1-minute points for the
    last six days where they are still served, 5-minute points before that
    (or for the whole window once the 1-minute points have expired). Each
    point keeps its bucket width ``r`` in seconds: 0 is an exact tick, and a
    settled market's series ends with its settlement point."""
    fine = _series(session, token, max(start, end - FINE_SPAN), end, FINE)
    fine_from = min((int(p["timestamp"]) for p in fine), default=None)
    coarse_end = (
        datetime.fromtimestamp(fine_from, UTC) if fine_from is not None else end
    )
    coarse = []
    t = start
    while t < coarse_end:
        stop = min(t + COARSE_SPAN, coarse_end)
        coarse += _series(session, token, t, stop, COARSE)
        t = stop
    points = {}
    for p in coarse + fine:  # the 1-minute point wins a shared timestamp
        points[int(p["timestamp"])] = {
            "t": int(p["timestamp"]),
            "p": float(p["price"]),
            "r": int(p.get("resolution_seconds", 0)),
        }
    return [points[k] for k in sorted(points)]


def _priority(job: tuple[Path, str, dict, str]) -> tuple:
    """Moneylines, then spreads and totals, then the rest; oldest game first
    within each, since the oldest 1-minute points expire first."""
    kind = job[2].get("sportsMarketType") or "moneyline"
    m = GAME_SLUG.match(job[3])
    rank = 0 if kind == "moneyline" else 1 if kind in ("spreads", "totals") else 2
    return (rank, m.group(3) if m else "", job[3])


def _stat(path: Path) -> os.stat_result | None:
    """The file's stat, or None when there is no such file."""
    try:
        return path.stat()
    except FileNotFoundError:
        return None


def _saved_before(st: os.stat_result, closed: datetime | None) -> bool:
    """The file was written before its market closed."""
    return closed is not None and st.st_mtime < closed.timestamp()


def _touch(path: Path) -> None:
    """Mark a file as checked now (its mtime), without changing it."""
    try:
        os.utime(path)
    except OSError as err:
        log.warning("%s: %s", path, err)


def _saved_history(path: Path) -> list | None:
    """A saved price file's points; None when it cannot be read."""
    saved = _read_or_none(path)
    history = saved.get("history") if isinstance(saved, dict) else None
    return history if isinstance(history, list) else None


def _merged(old: list[dict], new: list[dict]) -> list[dict]:
    """old's points, plus new's at timestamps old lacks. An earlier answer is
    at least as fine as a later one: the finer points expire first."""
    points = {p["t"]: p for p in new}
    points.update((p["t"], p) for p in old)
    return [points[t] for t in sorted(points)]


def archive_prices(
    session: requests.Session, kinds: set[str] | None
) -> tuple[int, int, bool]:
    """Every market of every game, token by token over the market's window.
    Both sides of a moneyline (``p`` may not be complementary), one side
    elsewhere. Returns (saved, failed, stopped early).

    An empty answer is saved, so the file records the attempt, and counts as
    a failure; while the market is recent the next runs ask again, and an
    answer that is still empty then is not counted again. A file saved before
    its market closed is asked again once it has closed, and the new points
    are added to the saved ones; an answer that adds nothing leaves the file
    as it was (only its mtime moves, so it is not asked again)."""
    since = datetime.now(UTC) - RECHECK
    jobs: list[tuple[Path, str, dict, str]] = []
    again: dict[Path, list] = {}  # saved points of each file asked again
    unreadable = 0
    skipped: list[Path] = []  # event files that cannot be read
    for slug, m in markets(kinds, skipped):
        tokens = json.loads(m.get("clobTokenIds") or "[]")
        if (m.get("sportsMarketType") or "moneyline") != "moneyline":
            tokens = tokens[:1]
        closed = _time(m.get("closedTime"))
        end = closed or _time(m.get("endDate"))
        for side, token in enumerate(tokens):
            path = OUT / "prices" / slug / f"{m['id']}_{side}.json.gz"
            st = _stat(path)
            if st is None:
                jobs.append((path, token, m, slug))
                continue
            if end is None or end < since:
                continue
            opened = _saved_before(st, closed)
            if not opened and st.st_size >= EMPTY_FILE_BYTES:
                continue
            old = _saved_history(path)
            if old is None:
                unreadable += 1
                old = []
            elif old and not opened:
                continue
            jobs.append((path, token, m, slug))
            again[path] = old
    jobs.sort(key=_priority)
    log.info(
        "%d tokens to fetch in %d games (%d saved before close, empty or "
        "unreadable, asked again)",
        len(jobs),
        len({j[3] for j in jobs}),
        len(again),
    )
    saved = still_empty = timeless = in_a_row = 0
    failed = unreadable + len(skipped)
    for i, (path, token, m, _slug) in enumerate(jobs):
        start = _time(m.get("startDate")) or _time(m.get("createdAt"))
        end = _time(m.get("closedTime")) or _time(m.get("endDate"))
        if not start or not end:
            timeless += 1
            continue
        try:
            hist = price_history(session, token, start, end + timedelta(hours=1))
        except Refused:
            raise
        except ITEM_ERRORS as err:
            failed += 1
            in_a_row += 1
            log.warning("prices: %s (%s) failed: %s", m["id"], path.name, err)
            if in_a_row >= FAILURES_IN_A_ROW:
                log.error("prices: %d tokens in a row failed: stopping", in_a_row)
                return saved, failed, True
            continue
        in_a_row = 0
        if path in again:
            old = again[path]
            merged = _merged(old, hist)
            if len(merged) == len(old):
                still_empty += 1
                _touch(path)
                continue
            hist = merged
            saved += 1
        elif hist:
            saved += 1
        else:
            failed += 1
        write_json(
            path,
            {"market": m["id"], "token": token, "source": PRICES, "history": hist},
        )
        if i % 500 == 0:
            log.info("prices: %d of %d tokens", i, len(jobs))
    log.info(
        "prices done: %d saved, %d failed (%d unreadable), %d unchanged, "
        "%d without a start or end time",
        saved,
        failed,
        unreadable + len(skipped),
        still_empty,
        timeless,
    )
    return saved, failed, False


def market_trades(session: requests.Session, condition: str) -> list[dict]:
    rows, cursor = [], None
    while True:
        params = {"cursor": cursor} if cursor else {"limit": 1000}
        page = get(session, f"{DATA}/v2/trades", condition=condition, **params)
        rows += [{k: r.get(k) for k in TRADE_FIELDS} for r in page.get("data", [])]
        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return rows


def _trade_count(path: Path) -> int | None:
    """The number of trades in a saved file; None when it cannot be read."""
    try:
        with gzip.open(path, "rt", newline="") as f:
            return max(len(f.read().splitlines()) - 1, 0)
    except UNREADABLE as err:
        log.warning("%s: cannot be read (%s); fetched again", path, err)
        return None


def archive_trades(
    session: requests.Session, kinds: set[str] | None
) -> tuple[int, int, bool]:
    """Every fill (taker side once), newest first as served. Only time, side,
    outcome, price and size are kept: no wallets or names. Returns (saved,
    failed, stopped early).

    A file saved before its market closed is asked again once it has closed
    (within RECHECK), and one with no trades once more by the next day's run
    (TRADES_RECHECK); the new list replaces the file only when it is at least
    as long."""
    skipped: list[Path] = []  # event files that cannot be read
    todo = markets(kinds, skipped)
    log.info("%d markets", len(todo))
    now = datetime.now(UTC)
    saved = still_empty = in_a_row = 0
    failed = len(skipped)
    for i, (slug, m) in enumerate(todo):
        path = OUT / "trades" / slug / f"{m['id']}.csv.gz"
        if not m.get("conditionId"):
            continue
        st = _stat(path)
        old_rows = None  # the saved file's trades, when it is asked again
        if st is not None:
            closed = _time(m.get("closedTime"))
            end = closed or _time(m.get("endDate"))
            opened = _saved_before(st, closed) and closed >= now - RECHECK
            small = st.st_size < EMPTY_FILE_BYTES
            if not (opened or (small and end and end >= now - TRADES_RECHECK)):
                continue
            old_rows = _trade_count(path)
            if old_rows is None:
                failed += 1
                old_rows = 0
            elif old_rows and not opened:
                continue
        try:
            rows = market_trades(session, m["conditionId"])
        except Refused:
            raise
        except ITEM_ERRORS as err:
            # No file is written, so the next run tries this market again.
            failed += 1
            in_a_row += 1
            log.warning("trades: skipping %s for now: %s", m["id"], err)
            if in_a_row >= FAILURES_IN_A_ROW:
                log.error("trades: %d markets in a row failed: stopping", in_a_row)
                return saved, failed, True
            continue
        in_a_row = 0
        if old_rows is not None and (not rows or len(rows) < old_rows):
            still_empty += 1
            _touch(path)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRADE_FIELDS)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["timestamp"] or 0))
        tmp.rename(path)
        saved += 1
        if i % 50 == 0:
            log.info("trades: %d of %d markets", i, len(todo))
    log.info(
        "trades done: %d saved, %d failed, %d asked again and unchanged",
        saved,
        failed,
        still_empty,
    )
    return saved, failed, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["events", "prices", "trades"])
    parser.add_argument(
        "--kinds",
        nargs="*",
        default=None,
        help="market types (moneyline, spreads, totals); default all for "
        "prices, moneyline for trades",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(OUT / "archive.log"),
        ],
    )
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    # "--kinds all" means every market type (trades default to moneylines).
    every = args.kinds == ["all"]
    kinds = set(args.kinds) if args.kinds and not every else None
    outcome = None
    try:
        if args.step == "events":
            outcome = (*find_events(session), False)
        elif args.step == "prices":
            outcome = archive_prices(session, kinds)
        else:
            outcome = archive_trades(session, None if every else kinds or {"moneyline"})
    except Refused as err:
        log.error("stopped: %s", err)
        sys.exit(2)
    if outcome:
        saved, failed, stopped = outcome
        if stopped or run_failed(saved, failed):
            sys.exit(1)


if __name__ == "__main__":
    main()
