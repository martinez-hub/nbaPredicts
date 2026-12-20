"""Archive Polymarket's NBA game prices (1-minute) and trades, kept local.

Polymarket's prices carry timestamps and are free from 2024-25. Its Data API
keeps 1-minute points for only about a week (5-minute for about two months),
so the history is archived while it is served. Files written before
2026-12-11 came from the CLOB's batch route, which served 1-minute points for
the whole window; later files have 5-minute points for any part of a window
older than the 1-minute horizon (each point records its width).

Research only: nothing here trades. Everything stays in data_local/ (never
the repo or the site), requests go one at a time with a plain client name,
and a refusal stops the run rather than being worked around.

    uv run python scripts/polymarket_archive.py events   # find the games
    uv run python scripts/polymarket_archive.py prices   # 1-minute prices
    uv run python scripts/polymarket_archive.py trades   # moneyline trades

Each step skips what is already on disk, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from nbapredicts.collect import Store

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_text, retry_after  # noqa: E402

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


# --------------------------------------------------------------------------
# Events: one per game
# --------------------------------------------------------------------------


EVENTS_PAGE = 100


def series_events(session: requests.Session) -> list[dict]:
    """Settled game events in Polymarket's NBA series (2025-26 on).

    The endpoint refuses offsets past 2,000 (a 422 since 2026-11-26), so the
    pages are keyed on startDate instead: each request starts one second
    before the last startDate seen, and events already seen are dropped.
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


def find_events(session: requests.Session) -> None:
    teams = json.loads((ROOT / "data" / "teams.json").read_text())
    events = series_events(session)
    log.info("series %d: %d settled game events", NBA_SERIES, len(events))
    codes = team_codes(events, teams)
    if len(codes) < 30:
        log.warning("learned codes for %d teams only: %s", len(codes), codes)
    for e in events:
        path = OUT / "events" / f"{e['slug']}.json.gz"
        if not path.exists():
            write_json(path, e)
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
    for _, g in games.sort_values("start").iterrows():
        if g["game_id"] in was_missing and g["start"] < settled:
            missing.append(g["game_id"])
            continue
        away, home = codes.get(g["away_id"]), codes.get(g["home_id"])
        if not away or not home:
            continue
        cands = slug_candidates(away, home, g)
        if any(c in known for c in cands):
            continue
        found = None
        for slug in cands:
            hits = get(session, f"{GAMMA}/events", slug=slug)
            if hits:
                found = hits[0]
                break
        if found:
            write_json(OUT / "events" / f"{found['slug']}.json.gz", found)
            known.add(found["slug"])
        else:
            missing.append(g["game_id"])
    log.info("%d events on disk; %d games with no event", len(known), len(missing))
    atomic_write_text(missing_path, json.dumps(missing))


def markets(kinds: set[str] | None) -> list[tuple[str, dict]]:
    out = []
    for path in sorted((OUT / "events").glob("*.json.gz")):
        event = read_json(path)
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


# The CLOB's price-history routes (GET /prices-history, POST
# /batch-prices-history) return 410 Gone since 2026-12-11. The Data API's
# /v2/prices-history replaced them: one token per request, a start/end window
# of at most 15 days, up to 10,000 points a page. It keeps 1-minute points
# for about a week and 5-minute points for about two months.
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


def archive_prices(session: requests.Session, kinds: set[str] | None) -> None:
    """Every market of every game, token by token over the market's window.
    Both sides of a moneyline (``p`` may not be complementary), one side
    elsewhere."""
    jobs: list[tuple[Path, str, dict, str]] = []
    for slug, m in markets(kinds):
        tokens = json.loads(m.get("clobTokenIds") or "[]")
        if (m.get("sportsMarketType") or "moneyline") != "moneyline":
            tokens = tokens[:1]
        for side, token in enumerate(tokens):
            path = OUT / "prices" / slug / f"{m['id']}_{side}.json.gz"
            if not path.exists():
                jobs.append((path, token, m, slug))
    jobs.sort(key=_priority)
    log.info("%d tokens to fetch in %d games", len(jobs), len({j[3] for j in jobs}))
    for i, (path, token, m, _slug) in enumerate(jobs):
        start = _time(m.get("startDate")) or _time(m.get("createdAt"))
        end = _time(m.get("closedTime")) or _time(m.get("endDate"))
        if not start or not end:
            continue
        hist = price_history(session, token, start, end + timedelta(hours=1))
        write_json(
            path,
            {"market": m["id"], "token": token, "source": PRICES, "history": hist},
        )
        if i % 500 == 0:
            log.info("prices: %d of %d tokens", i, len(jobs))
    log.info("prices done")


def market_trades(session: requests.Session, condition: str) -> list[dict]:
    rows, cursor = [], None
    while True:
        params = {"cursor": cursor} if cursor else {"limit": 1000}
        page = get(session, f"{DATA}/v2/trades", condition=condition, **params)
        rows += [{k: r.get(k) for k in TRADE_FIELDS} for r in page.get("data", [])]
        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return rows


def archive_trades(session: requests.Session, kinds: set[str] | None) -> None:
    """Every fill (taker side once), newest first as served. Only time, side,
    outcome, price and size are kept: no wallets or names."""
    todo = markets(kinds)
    log.info("%d markets", len(todo))
    for i, (slug, m) in enumerate(todo):
        path = OUT / "trades" / slug / f"{m['id']}.csv.gz"
        if path.exists() or not m.get("conditionId"):
            continue
        try:
            rows = market_trades(session, m["conditionId"])
        except (RuntimeError, requests.HTTPError) as err:
            if isinstance(err, Refused):
                raise
            # No file is written, so the next run tries this market again.
            log.warning("trades: skipping %s for now: %s", m["id"], err)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRADE_FIELDS)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["timestamp"] or 0))
        tmp.rename(path)
        if i % 50 == 0:
            log.info("trades: %d of %d markets", i, len(todo))
    log.info("trades done")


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
    try:
        if args.step == "events":
            find_events(session)
        elif args.step == "prices":
            archive_prices(session, kinds)
        else:
            archive_trades(session, None if every else kinds or {"moneyline"})
    except Refused as err:
        log.error("stopped: %s", err)
        sys.exit(2)


if __name__ == "__main__":
    main()
