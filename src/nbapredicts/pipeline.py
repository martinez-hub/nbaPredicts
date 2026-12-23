"""The daily job: collect, retrain, forecast, score and publish.

Every run is idempotent. Predictions are logged per game and overwritten until
tip-off, so the logged prediction for a finished game is the last one made
before it started; the live track record on the page is computed from that log.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .collect import (
    EASTERN,
    FIRST_SEASON,
    Store,
    current_season,
    fetch_injuries,
    update,
)
from .espn import ESPNClient, ESPNError, fetch_rosters
from .features import (
    FEATURES,
    apply_pregame_availability,
    build_features,
    current_rosters,
    player_values,
    pregame_availability,
    team_state,
)
from .finetune import daily_finetune
from .forecast import (
    COVARIATES,
    MODEL_ID,
    PLAYER_STATS,
    TimesFM,
    forecast_player_lines,
    forecast_team_points,
    margin_per_logit,
    player_frame,
    split_total,
    team_frame,
)
from .impact import (
    IMPACT_FEATURES,
    apply_impact,
    live_impact,
    monthly_ratings,
    pregame_impact,
)
from .injuries import combine, official_injuries
from .injury_history import load_history, missing_recent_days
from .line_memory import expected_line
from .market import fetch_odds
from .stack import LINE_SHARE, ExpectedLineWinner, StackedWinner
from .stints import fetch_plays
from .stints import update as update_stints
from .winner import WinnerConfig, WinnerModel, fit

log = logging.getLogger(__name__)

MODEL_FEATURES = [*FEATURES, *IMPACT_FEATURES]

WINDOW_DAYS = 3  # upcoming games shown: today and the next two days (ET)
RESULT_DAYS = 7  # finished games listed under recent results
STALE_HOURS = 8  # a game still "scheduled" this long after its start is stale
NO_LINE_RECHECK = pd.Timedelta(days=7)  # a game found without a line, asked again
NO_LINE_MAX = 100  # earlier seasons' games without a line asked per run


def season_label(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def select_upcoming(games: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    sched = games[(games["status"] == "scheduled") & (games["start"] > now)]
    # Calendar days: a fixed 48 hours ends a day early or late across a DST
    # change.
    today = now.tz_convert(EASTERN).date()
    last = today + timedelta(days=WINDOW_DAYS - 1)
    window = sched[(sched["date"] >= today) & (sched["date"] <= last)]
    if window.empty:  # between slates (All-Star break, offseason): the next 10
        window = sched.head(10)
    return window.sort_values(["start", "game_id"])


def load_teams(
    client: ESPNClient,
    path: Path,
    games: pd.DataFrame | None = None,
    season: int | None = None,
) -> dict[str, dict[str, Any]]:
    """ESPN's teams, cached in ``path``.

    The cache is refetched when ``games`` (``season``'s only, when given)
    name a team it lacks: a new or renumbered franchise would otherwise get
    no roster and no injury-report matches. Missing ids are ignored. Teams
    ESPN no longer lists stay in the file.
    """
    ids: set[str] = set()
    if games is not None and not games.empty:
        if season is not None:
            games = games[games["season"] == season]
        ids = set(pd.concat([games["home_id"], games["away_id"]]).dropna())
    cached: dict[str, dict[str, Any]] = {}
    if path.exists():
        cached = json.loads(path.read_text())
        if ids <= set(cached):
            return cached
    try:
        listed = {
            str(t["id"]): {
                "abbr": t["abbreviation"],
                "name": t["displayName"],
                "short": t.get("shortDisplayName") or t["name"],
                "color": "#" + (t.get("color") or "888888"),
            }
            for t in client.teams()
        }
    except (ESPNError, KeyError, IndexError, TypeError) as err:
        if not cached:
            raise
        log.warning("teams: refetch failed, keeping %s: %r", path.name, err)
        return cached
    teams = cached | listed
    if ids - set(teams):
        log.warning("teams: ESPN does not list %s", sorted(ids - set(teams)))
    path.write_text(json.dumps(teams, indent=1, sort_keys=True) + "\n")
    return teams


def roster_sources(failed: list[str], rosters: pd.DataFrame) -> dict[str, str]:
    """Where each team's roster came from: ``espn`` (its current roster) or
    ``box_score`` (its recent appearances, for a team in ``failed``, whose
    ESPN request failed; see ``current_rosters``, which also leaves out a
    player who joined the team after his latest game).

    Teams with no roster rows at all are absent.
    """
    fell_back = set(failed)
    return {
        tid: "box_score" if tid in fell_back else "espn"
        for tid in rosters["team_id"].unique()
    }


def stale_games(games: pd.DataFrame, now: pd.Timestamp, season: int) -> list[str]:
    """``season``'s games still "scheduled" more than ``STALE_HOURS`` after
    their start.

    ESPN can answer a schedule request with status 200 and no events, and the
    store keeps the old rows, so a finished game stays "scheduled" with no
    error raised. Only ``season``'s schedule is collected again, so an older
    season's leftover is not reported.
    """
    if games.empty:
        return []
    late = games["start"] < now - pd.Timedelta(hours=STALE_HOURS)
    mask = (games["status"] == "scheduled") & late & (games["season"] == season)
    return sorted(games.loc[mask, "game_id"])


def _warn(message: str) -> None:
    """Log ``message`` and print it as a GitHub Actions warning annotation
    (recognized only at the start of a stdout line)."""
    log.warning(message)
    print(f"::warning::{message}", flush=True)


def gather_injuries(
    client: ESPNClient,
    upcoming_ids: list[str],
    season: int,
    now: pd.Timestamp,
    teams: dict[str, dict[str, Any]],
    rosters: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """ESPN's injury list, refined by the NBA's official report when reachable.

    Never raises: if the official report is blocked or does not parse, the run
    goes on with ESPN's list alone.
    """
    espn = fetch_injuries(client, upcoming_ids)
    official, source = pd.DataFrame(), "ESPN"
    if upcoming_ids:
        try:
            official, url, _ = official_injuries(season, now, teams, rosters)
            if url and not official.empty:
                source = "NBA official report " + url.rsplit("/", 1)[-1]
        except Exception as err:  # network, WAF, or PDF layout changes
            log.warning("official injury report unavailable: %s", err)
    return combine(espn, official), source


def fetch_market(client: ESPNClient, upcoming: pd.DataFrame) -> dict[str, dict]:
    """Current consensus lines for the slate, keyed by game id.

    Same source and margin removal (power method, median across books) as
    the historical lines in ``data/odds``, so live and training values agree.
    """
    odds = fetch_odds(client, upcoming["game_id"].tolist())
    lines = {}
    for r in odds.itertuples(index=False):
        lines[r.game_id] = {
            "game_id": r.game_id,
            "books": int(r.books),
            "p_market": float(r.p_close),
            "spread": None if pd.isna(r.spread_close) else float(r.spread_close),
            "p_open": None if pd.isna(r.p_open) else float(r.p_open),
        }
    log.info("market lines for %d of %d games", len(lines), len(upcoming))
    return lines


class _NoteFailures:
    """Passes odds requests on to ``client`` and notes the game ids whose
    request raised: ``fetch_odds`` returns no row both for those and for a
    game with no line."""

    def __init__(self, client: ESPNClient) -> None:
        self.client = client
        self.failed: set[str] = set()

    def get_url(self, url: str, **params: Any) -> dict[str, Any]:
        try:
            return self.client.get_url(url, **params)
        except ESPNError:
            self.failed.add(url.split("/events/")[1].split("/")[0])
            raise


def update_season_odds(
    store: Store,
    client: ESPNClient,
    games: pd.DataFrame,
    season: int,
    now: pd.Timestamp,
) -> int:
    """``update_odds`` for the finals worth asking about on this run.

    ESPN has no line for some finished games, and those never get an odds
    row. A game asked and found without one is noted in the ``odds_no_line``
    table and asked again only after ``NO_LINE_RECHECK``. Asked each run:
    ``season``'s finals of the last three days (their close can still
    change), ``season``'s other finals without a line and not checked
    lately, and at most ``NO_LINE_MAX`` such finals of earlier seasons,
    newest first. A game with a line gets the row ``update_odds`` gives it
    when called with every season's games. A request that fails is not
    noted, so the game is asked again on the next run.
    """
    odds = store.load("odds")
    have = set(odds["game_id"]) if not odds.empty else set()
    checked = store.load("odds_no_line")
    lately = set()
    if not checked.empty:
        at = pd.to_datetime(checked["checked_at"], utc=True)
        lately = set(checked.loc[at > now - NO_LINE_RECHECK, "game_id"])
    finals = games[games["status"] == "final"]
    this = finals[finals["season"] == season]
    recent = this[this["start"] >= this["start"].max() - pd.Timedelta(days=3)]
    gaps = finals[~finals["game_id"].isin(have | lately)]
    earlier = gaps[gaps["season"] < season].sort_values("start", ascending=False)
    ask = pd.concat(
        [recent, gaps[gaps["season"] == season], earlier.head(NO_LINE_MAX)]
    ).drop_duplicates("game_id")
    if ask.empty:
        return 0
    # update_odds asks for every game in ``ask``: each lacks a line or is
    # within three days of the newest final in it.
    noting = _NoteFailures(client)
    n = update_odds(store, noting, ask)
    found = store.load("odds")
    answered = ask[~ask["game_id"].isin(noting.failed)]
    found_ids = set(found["game_id"]) if not found.empty else set()
    no_line = answered.loc[~answered["game_id"].isin(found_ids), ["game_id", "season"]]
    if not no_line.empty:
        no_line = no_line.assign(checked_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if not checked.empty:
            keep = checked[~checked["game_id"].isin(no_line["game_id"])]
            no_line = pd.concat([keep, no_line], ignore_index=True)
        store.save("odds_no_line", no_line.sort_values("game_id"))
    return n


def update_odds(store: Store, client: ESPNClient, games: pd.DataFrame) -> int:
    """Closing lines for finished games not yet in ``data/odds``.

    The last three days are refetched so a line captured before tip-off is
    replaced by the final close.
    """
    odds = store.load("odds")
    finals = games[games["status"] == "final"]
    have = set(odds["game_id"]) if not odds.empty else set()
    recent = finals["start"] >= finals["start"].max() - pd.Timedelta(days=3)
    todo = finals[~finals["game_id"].isin(have) | recent]
    if todo.empty:
        return 0
    new = fetch_odds(client, todo["game_id"].tolist())
    new["season"] = new["game_id"].map(finals.set_index("game_id")["season"])
    if not odds.empty:
        new = pd.concat([odds[~odds["game_id"].isin(new["game_id"])], new])
    store.save("odds", new)
    return len(todo)


# --------------------------------------------------------------------------
# Prediction log and track record
# --------------------------------------------------------------------------


FIRST_LINE = ["first_line_at", "first_line_p_home", "first_line_p_market"]


def with_first_line(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Keep each game's first prediction made with a betting line posted.

    Later runs replace a game's row until tip-off, so only the last pick
    would survive: made minutes before tip-off, against a line that is
    nearly the close. The first pick with a line, and that line, show
    whether the model knew something the market priced in only later.
    """
    # Whole columns with explicit types: pandas 3 rejects partial copies
    # across dtypes, even empty ones (a slate with no line, or no earlier
    # pick).
    new = new.copy()
    at = pd.Series(np.nan, index=new.index, dtype=object)
    p_home = pd.Series(np.nan, index=new.index, dtype=float)
    p_market = pd.Series(np.nan, index=new.index, dtype=float)
    if not old.empty and "first_line_at" in old:
        prev = (
            old.dropna(subset=["first_line_at"])
            .drop_duplicates("game_id", keep="last")
            .set_index("game_id")
        )
        gid = new["game_id"]
        at = gid.map(prev["first_line_at"]).astype(object)
        p_home = pd.to_numeric(gid.map(prev["first_line_p_home"]), errors="coerce")
        p_market = pd.to_numeric(gid.map(prev["first_line_p_market"]), errors="coerce")
    market = pd.to_numeric(new["p_market"], errors="coerce")
    fresh = at.isna() & market.notna()
    new["first_line_at"] = at.where(~fresh, new["predicted_at"].astype(object))
    new["first_line_p_home"] = p_home.where(
        ~fresh, pd.to_numeric(new["p_home"], errors="coerce")
    )
    new["first_line_p_market"] = p_market.where(~fresh, market)
    return new


def _brier_gap(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[float]:
    """Mean Brier(a) - Brier(b) and its paired bootstrap 95% interval."""
    d = (a - y) ** 2 - (b - y) ** 2
    boots = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    return [float(d.mean()), *np.percentile(boots, [2.5, 97.5]).tolist()]


def log_predictions(
    store: Store, name: str, new: pd.DataFrame, games: pd.DataFrame
) -> pd.DataFrame:
    """Upsert ``new`` into the ``name`` log, never touching started games.

    A game in ``new`` replaces all of that game's logged rows, so a player
    an earlier run listed and this run does not leaves no row behind.
    """
    old = store.load(name)
    if new.empty:  # no slate (offseason, or nothing scheduled yet)
        return old
    if not old.empty:
        started = set(games.loc[games["status"] != "scheduled", "game_id"])
        # Rows for games that have started are frozen; the rest are replaced.
        replace = new[~new["game_id"].isin(started)]
        old = old[~old["game_id"].isin(replace["game_id"])]
        merged = pd.concat([old, replace], ignore_index=True)
    else:
        merged = new
    if not merged.empty:
        store.save(name, merged)
    return merged


def _finite(x: Any) -> Any:
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return _finite(obj)


def _pts_mae(
    df: pd.DataFrame, home: str = "pred_home_pts", away: str = "pred_away_pts"
) -> float:
    """Mean absolute error of the ``home`` and ``away`` points columns."""
    return float(
        pd.concat([df[home] - df["home_pts"], df[away] - df["away_pts"]]).abs().mean()
    )


def track_record(
    preds: pd.DataFrame,
    player_preds: pd.DataFrame,
    games: pd.DataFrame,
    player_box: pd.DataFrame,
    season: int,
    now: pd.Timestamp,
    odds: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    finals = games[games["status"] == "final"]
    if preds.empty:
        return {}, []
    scored = preds.merge(
        finals[["game_id", "date", "home_pts", "away_pts"]], on="game_id", how="inner"
    )
    scored = scored[scored["season"] == season]
    if scored.empty:
        return {"season": season_label(season), "n": 0}, []
    y = (scored["home_pts"] > scored["away_pts"]).astype(float)
    correct = (scored["p_home"] > 0.5) == (y == 1)
    # Predicted after the fact by `nbapredicts backfill` (see backfill.py).
    backfilled = (
        scored["backfilled"].eq(True)
        if "backfilled" in scored
        else pd.Series(False, index=scored.index)
    )
    scored = scored.assign(backfilled=backfilled)
    record: dict[str, Any] = {
        "season": season_label(season),
        "n": int(len(scored)),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "brier": float(((scored["p_home"] - y) ** 2).mean()),
        "team_pts_mae": _pts_mae(scored),
    }
    if backfilled.any():
        record["backfilled"] = int(backfilled.sum())
        record["before_tipoff"] = {
            "n": int((~backfilled).sum()),
            "correct": int(correct[~backfilled].sum()),
        }
    if "tfm_home_pts" in scored:
        # TimesFM's own per-team points beside the published ones (its total
        # split by the winner pick), on the rows that log both.
        raw = scored.dropna(subset=["tfm_home_pts", "tfm_away_pts"])
        if not raw.empty:
            record["team_pts_mae_tfm"] = _pts_mae(raw, "tfm_home_pts", "tfm_away_pts")
            record["team_pts_mae_split"] = _pts_mae(raw)
            record["team_pts_n_split"] = int(len(raw))
    if "p_market" in scored:
        both = scored.dropna(subset=["p_market"])
        if not both.empty:
            yb = (both["home_pts"] > both["away_pts"]).astype(float)
            record["vs_market"] = {
                "n": int(len(both)),
                "equine_correct": int(((both["p_home"] > 0.5) == (yb == 1)).sum()),
                "market_correct": int(((both["p_market"] > 0.5) == (yb == 1)).sum()),
                "equine_brier": float(((both["p_home"] - yb) ** 2).mean()),
                "market_brier": float(((both["p_market"] - yb) ** 2).mean()),
                "brier_gap": _brier_gap(
                    yb.to_numpy(),
                    both["p_home"].to_numpy(),
                    both["p_market"].to_numpy(),
                ),
            }
    if "first_line_p_home" in scored and odds is not None and not odds.empty:
        # The first pick made with a line posted, against that line, the
        # closing line, and where the line went in between.
        early = scored[~scored["backfilled"]].dropna(
            subset=["first_line_p_home", "first_line_p_market"]
        )
        early = early.merge(odds[["game_id", "p_close"]], on="game_id", how="inner")
        early = early.dropna(subset=["p_close"])
        if not early.empty:
            ye = (early["home_pts"] > early["away_pts"]).astype(float).to_numpy()
            pick = early["first_line_p_home"].to_numpy(float)
            then = early["first_line_p_market"].to_numpy(float)
            close = early["p_close"].to_numpy(float)
            lead = pd.to_datetime(early["start"], utc=True) - pd.to_datetime(
                early["first_line_at"], utc=True
            )
            toward, moved = np.sign(pick - then), np.sign(close - then)
            both_moved = (toward != 0) & (moved != 0)
            record["early"] = {
                "n": int(len(early)),
                "hours_before": float(lead.dt.total_seconds().median() / 3600),
                "pick_brier": float(((pick - ye) ** 2).mean()),
                "line_brier": float(((then - ye) ** 2).mean()),
                "close_brier": float(((close - ye) ** 2).mean()),
                "vs_line": _brier_gap(ye, pick, then),
                "vs_close": _brier_gap(ye, pick, close),
                # Did the line move toward the pick before tip-off?
                "moved_toward": int((toward == moved)[both_moved].sum()),
                "moved_n": int(both_moved.sum()),
                "clv": float((toward * (close - then)).mean()),
            }
    if not player_preds.empty:
        # Only each game's last run before tip-off. A player an earlier run
        # listed and the last one left out may still have a row in the log;
        # that projection did not stand at tip-off.
        # A row without a stamp beside stamped rows counts as an earlier run;
        # a game none of whose rows has a stamp keeps them all.
        if "predicted_at" in player_preds:
            stamp = pd.to_datetime(
                player_preds["predicted_at"], utc=True, errors="coerce"
            )
            last = stamp.groupby(player_preds["game_id"]).transform("max")
            player_preds = player_preds[(stamp == last) | last.isna()]
        player_preds = player_preds.drop_duplicates(
            ["game_id", "athlete_id"], keep="last"
        )
        pp = player_preds.merge(
            player_box[["game_id", "athlete_id", "dnp", *PLAYER_STATS]],
            on=["game_id", "athlete_id"],
            how="inner",
            suffixes=("", "_actual"),
        )
        pp = pp[(~pp["dnp"]) & pp["game_id"].isin(scored["game_id"])]
        record["player_mae"] = {
            s: float((pp[s] - pp[f"{s}_actual"]).abs().mean()) for s in PLAYER_STATS
        }
        record["player_n"] = int(len(pp))

    recent_cut = now.tz_convert(EASTERN).date() - timedelta(days=RESULT_DAYS)
    recent = scored[scored["date"] >= recent_cut].sort_values("start", ascending=False)
    results = [
        {
            "game_id": r.game_id,
            "date": str(r.date),
            "home": r.home_id,
            "away": r.away_id,
            "home_pts": r.home_pts,
            "away_pts": r.away_pts,
            "p_home": r.p_home,
            "p_market": getattr(r, "p_market", None),
            "pred_home_pts": r.pred_home_pts,
            "pred_away_pts": r.pred_away_pts,
            "correct": bool((r.p_home > 0.5) == (r.home_pts > r.away_pts)),
            "backfilled": bool(r.backfilled),
        }
        for r in recent.itertuples()
    ]
    return record, results


# --------------------------------------------------------------------------
# Daily run
# --------------------------------------------------------------------------


def model_features(
    games: pd.DataFrame,
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
    stints: pd.DataFrame,
    pv: pd.DataFrame,
    reports: pd.DataFrame,
    teams: dict[str, dict[str, Any]],
    *,
    upcoming: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    rosters: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``team_state`` and the win model's inputs: one row per game, final or in
    ``upcoming``, with ``MODEL_FEATURES``.

    ``pv`` is ``player_values(player_box, games)`` and ``teams`` is teams.json.
    A final whose box score is missing still counts toward rest and record, and
    a missing pace is filled from earlier games only. Finished games get the
    availability and impact that were knowable before tip-off (roster and that
    day's official report, from ``reports``). Upcoming ones get theirs from
    ``rosters`` and ``injuries``, today's.
    """
    ids = [] if upcoming is None else upcoming["game_id"].tolist()
    state = team_state(
        games,
        team_box,
        pv,
        ids,
        injuries,
        rosters,
        all_finals=True,
        past_pace=True,
    )
    feats = build_features(games, state, ids)
    team_ids = {t["name"]: tid for tid, t in teams.items()}
    feats = apply_pregame_availability(
        feats, pregame_availability(pv, games, reports, team_ids)
    )
    ratings = monthly_ratings(player_box, games, stints)
    impact = pregame_impact(pv, player_box, games, reports, team_ids, ratings)
    if upcoming is not None:
        live = live_impact(rosters, player_box, games, ratings, injuries, upcoming)
        impact = pd.concat([impact, live], ignore_index=True)
    return state, apply_impact(feats, impact)


def known_lines(odds: pd.DataFrame, market: dict[str, dict]) -> pd.Series:
    """Home win chance by game id: closing lines of finished games, today's of
    upcoming ones."""
    closing = odds.drop_duplicates("game_id", keep="last").set_index("game_id")
    today = {gid: line["p_market"] for gid, line in market.items()}
    lines = pd.concat([closing["p_close"], pd.Series(today, dtype=float)])
    return lines[~lines.index.duplicated(keep="last")]


def pick_games(
    up: pd.DataFrame, model: WinnerModel, train: pd.DataFrame, line: pd.Series
) -> pd.DataFrame:
    """``up`` with each game's pick. ``p_home`` comes from the best of three
    models that can be used, named in ``basis``:

    - "line": the game has a line (``line``, a home win chance per row of ``up``);
    - "earlier lines": it has none yet, but both teams' recent games had one;
    - "form": neither, so ``model``, on the game features alone.

    ``p_model`` and ``novelty`` are always ``model``'s. ``train`` is the finished
    games with a closing line (``p_close``) and an ``expected_line``.
    """
    out = pd.concat([up, model.predict(up)], axis=1)
    out["p_model"] = out["p_home"]
    out["uses_line"] = line.notna().to_numpy()
    out["basis"] = np.where(out["uses_line"], "line", "form")
    has_line = out["uses_line"]
    if has_line.any():
        stacked = StackedWinner.fit(train, features=MODEL_FEATURES)
        p = stacked.predict(out[has_line], line[has_line].astype(float))
        out.loc[has_line, "p_home"] = p["p_home"]
    early = ~has_line & out["expected_line"].notna()
    if early.any():
        p = ExpectedLineWinner.fit(train).predict(out[early])
        out.loc[early, "p_home"] = p["p_home"]
        out.loc[early, "basis"] = "earlier lines"
    return out


def winner_info(
    cfg: WinnerConfig,
    trained_on: int,
    stack_trained_on: int,
    using_line: int,
    epochs: int,
) -> dict[str, Any]:
    """How ``latest.json`` describes the win model: its encoder, features and
    training sizes, the line-anchored model stacked on it, and the model for
    games with no line yet."""
    # A noun phrase the page sets inside a sentence; mirroring is its own flag.
    widths = [len(MODEL_FEATURES) + cfg.mirror, *cfg.hidden, cfg.emb_dim]
    embedding = (
        "spectrally normalized residual layers, " if cfg.encoder == "snres" else "MLP "
    ) + "→".join(map(str, widths))
    return {
        "embedding": embedding,
        "mirrored": cfg.mirror,
        "features": MODEL_FEATURES,
        "trained_on": trained_on,
        "stacked": {
            "inputs": ["betting line log-odds", "feature model log-odds"],
            "embedding": "MLP 2→8→4",
            "trained_on": stack_trained_on,
            "games_using_line": using_line,
        },
        # the pick before a game has a line
        "early": {
            "inputs": ["log-odds of the line expected from earlier games"],
            "line_share_of_target": LINE_SHARE,
        },
        "epochs": epochs,
    }


def daily(
    root: Path,
    store: Store,
    client: ESPNClient,
    now: pd.Timestamp | None = None,
    collect: bool = True,
    config: WinnerConfig | None = None,
    finetune: bool = True,
) -> dict[str, Any]:
    now = now or pd.Timestamp.now(tz="UTC")
    season = current_season(now.to_pydatetime())
    if collect:
        log.info("collect: %s", update(store, client, [season]))

    games = store.load("games")
    if collect:
        log.info(
            "odds: %d games asked",
            update_season_odds(store, client, games, season, now),
        )
    stale = stale_games(games, now, season)
    if stale:
        _warn(
            f"{len(stale)} games still scheduled more than {STALE_HOURS} h after "
            f"their start: {', '.join(stale)}"
        )
    team_box = store.load("team_box")
    player_box = store.load("player_box")
    if collect:
        log.info(
            "stints: %s",
            update_stints(
                store, games, player_box, lambda gid: fetch_plays(client, gid), now
            ),
        )
    teams = load_teams(client, store.data_dir / "teams.json", games, season)

    upcoming = select_upcoming(games, now)
    upcoming_ids = upcoming["game_id"].tolist()
    pv = player_values(player_box, games)
    # ESPN's current rosters decide who is on which team (offseason moves
    # count before a player suits up for his new team).
    roster_rows, failed = fetch_rosters(client, list(teams))
    espn_rosters = pd.DataFrame(roster_rows)
    rosters = current_rosters(pv, espn=espn_rosters, teams=failed, now=now)
    sources = roster_sources(failed, rosters)
    short = sorted(
        {*upcoming["home_id"], *upcoming["away_id"]}
        - {t for t, src in sources.items() if src == "espn"}
    )
    if short:
        _warn(
            "ESPN roster unavailable for teams "
            + ", ".join(f"{t} ({sources.get(t, 'none')})" for t in short)
        )
    injuries, injury_source = gather_injuries(
        client, upcoming_ids, season, now, teams, rosters
    )
    # Past games' official reports, rebuilt each run (never committed: the
    # league's data). Raises if too few game days have one.
    reports = load_history(root, games, teams, now)
    missing_days = missing_recent_days(reports, games, now)
    if missing_days:
        _warn(
            "no official injury report for recent game days "
            + ", ".join(missing_days)
            + "; every player counts as available on them"
        )
    market = fetch_market(client, upcoming)
    log.info("%d upcoming games, %d injury entries", len(upcoming_ids), len(injuries))

    state, feats = model_features(
        games,
        team_box,
        player_box,
        store.load("stints"),
        pv,
        reports,
        teams,
        upcoming=upcoming,
        injuries=injuries,
        rosters=rosters,
    )

    odds = store.load("odds")
    feats["expected_line"] = expected_line(feats, known_lines(odds, market))

    train = feats[(feats["status"] == "final") & (feats["season"] > FIRST_SEASON)]
    wm = fit(train, config, features=MODEL_FEATURES)
    wm.save(root / "models")
    WinnerModel.load(root / "models")  # the saved file must round-trip
    up = feats[feats["game_id"].isin(upcoming_ids)].reset_index(drop=True)
    stack_train = train.merge(odds[["game_id", "p_close"]], on="game_id", how="inner")
    p_line = up["game_id"].map(lambda g: market.get(g, {}).get("p_market"))
    winner = pick_games(up, wm, stack_train, p_line)
    log.info("winner: picks by basis %s", winner["basis"].value_counts().to_dict())

    # The point head's own deciles give the intervals (better calibrated in
    # the 2025-26 backtest than the separate quantile head), and that head is
    # what the daily fine-tune trains.
    tfm = TimesFM(quantile_head=False)
    tf = team_frame(state)
    pf = player_frame(pv, tf)
    fine_tune = daily_finetune(tfm, tf, pf) if finetune else {"used": False}
    team_pts = forecast_team_points(tfm, tf, upcoming_ids)
    # TimesFM forecasts each team's points from its own series, which picks
    # winners far worse than EQUINE; keep its total, split it by the pick.
    team_pts = split_total(
        team_pts,
        winner[["game_id", "home_id", "away_id", "p_home"]],
        margin_per_logit(odds),
    )
    lines = forecast_player_lines(tfm, pf, tf, rosters, upcoming_ids, injuries)

    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    pts = team_pts.set_index(["game_id", "team_id"]) if not team_pts.empty else None

    def team_pred(gid: str, tid: str, col: str) -> float:
        if pts is None or (gid, tid) not in pts.index:
            return float("nan")
        return float(pts.loc[(gid, tid), col])

    pred_rows = [
        {
            "game_id": r.game_id,
            "season": r.season,
            "start": r.start,
            "home_id": r.home_id,
            "away_id": r.away_id,
            "predicted_at": stamp,
            "p_home": r.p_home,
            "p_model": r.p_model,
            "uses_line": bool(r.uses_line),
            "novelty": r.novelty,
            "p_market": market.get(r.game_id, {}).get("p_market"),
            "p_open": market.get(r.game_id, {}).get("p_open"),
            "spread": market.get(r.game_id, {}).get("spread"),
            "pred_home_pts": team_pred(r.game_id, r.home_id, "pts"),
            "pred_away_pts": team_pred(r.game_id, r.away_id, "pts"),
            "tfm_home_pts": team_pred(r.game_id, r.home_id, "pts_tfm"),
            "tfm_away_pts": team_pred(r.game_id, r.away_id, "pts_tfm"),
            "backfilled": False,
        }
        for r in winner.itertuples()
    ]
    preds = log_predictions(
        store,
        "predictions",
        with_first_line(pd.DataFrame(pred_rows), store.load("predictions")),
        games,
    )
    if not lines.empty:
        pl = lines.merge(upcoming[["game_id", "season"]], on="game_id")
        pl["predicted_at"] = stamp
        player_preds = log_predictions(
            store,
            "player_predictions",
            pl[
                [
                    "game_id",
                    "season",
                    "athlete_id",
                    "team_id",
                    "name",
                    "predicted_at",
                    *PLAYER_STATS,
                ]
            ],
            games,
        )
    else:
        player_preds = store.load("player_predictions")

    record, results = track_record(
        preds, player_preds, games, player_box, season, now, odds=odds
    )

    inj_by_team: dict[str, list[dict[str, str]]] = {}
    for r in injuries.itertuples():
        inj_by_team.setdefault(r.team_id, []).append(
            {"name": r.name, "status": r.status}
        )

    def players_for(gid: str, tid: str) -> list[dict[str, Any]]:
        if lines.empty:
            return []
        rows = lines[(lines["game_id"] == gid) & (lines["team_id"] == tid)]
        rows = rows.sort_values("pts", ascending=False)
        keep = ["name", "status"] + [
            f"{s}{x}" for s in PLAYER_STATS for x in ("", "_lo", "_hi")
        ]
        return rows[keep].to_dict("records")

    out_games = []
    for r in winner.itertuples():
        out_games.append(
            {
                "game_id": r.game_id,
                "start": r.start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "date": str(r.date),
                "playoff": bool(r.playoff),
                "home": r.home_id,
                "away": r.away_id,
                "p_home": r.p_home,
                "p_model": r.p_model,
                "uses_line": bool(r.uses_line),
                # what p_home rests on: this game's line, the teams' earlier
                # lines, or the game features alone
                "basis": r.basis,
                "novelty": r.novelty,
                "market": market.get(r.game_id),
                "elo": {"home": r.home_elo, "away": r.away_elo},
                "rest": {"home": r.rest_home, "away": r.rest_away},
                "points": {
                    side: {
                        "mid": team_pred(r.game_id, tid, "pts"),
                        "lo": team_pred(r.game_id, tid, "pts_lo"),
                        "hi": team_pred(r.game_id, tid, "pts_hi"),
                    }
                    for side, tid in (("home", r.home_id), ("away", r.away_id))
                },
                "players": {
                    "home": players_for(r.game_id, r.home_id),
                    "away": players_for(r.game_id, r.away_id),
                },
                "roster_source": {
                    "home": sources.get(r.home_id, "none"),
                    "away": sources.get(r.away_id, "none"),
                },
                "injuries": {
                    "home": inj_by_team.get(r.home_id, []),
                    "away": inj_by_team.get(r.away_id, []),
                },
            }
        )

    finals = games[games["status"] == "final"]
    payload = {
        "generated_at": stamp,
        "season": season_label(season),
        "data": {
            "first_season": season_label(FIRST_SEASON),
            "games": int(len(finals)),
            "player_games": int((~player_box["dnp"]).sum()),
            "through": str(finals["date"].max()),
            "source": "ESPN public JSON API",
            "injuries": injury_source,
        },
        "models": {
            "winner": winner_info(
                config or WinnerConfig(),
                int(len(train)),
                int(len(stack_train)),
                int(winner["uses_line"].sum()),
                wm.epochs_trained,
            ),
            "forecast": {
                "library": "TimesFM",
                "version": version("timesfm"),
                "checkpoint": MODEL_ID,
                "xreg_mode": tfm.xreg_mode,
                "covariates": list(COVARIATES),
                "context": tfm.max_context,
                "fine_tune": fine_tune,
            },
        },
        "teams": teams,
        "games": out_games,
        "results": results,
        "record": record,
        "checks": {"stale_games": stale, "injury_days_missing": missing_days},
    }
    site_data = root / "site" / "data"
    site_data.mkdir(parents=True, exist_ok=True)
    (site_data / "latest.json").write_text(
        json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False)
    )
    return {"upcoming": len(out_games), "record": record, "generated_at": stamp}


def write_backtest(root: Path, result: dict[str, Any]) -> None:
    site_data = root / "site" / "data"
    site_data.mkdir(parents=True, exist_ok=True)
    result = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **result,
    }
    (site_data / "backtest.json").write_text(
        json.dumps(_clean(result), indent=1, allow_nan=False) + "\n"
    )
