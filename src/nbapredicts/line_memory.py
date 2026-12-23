"""The betting line to expect for a game, from the lines of earlier games.

Before a game has a line of its own, the lines its two teams had lately say how
strong the market thinks they are. ``expected_line`` rates every team from them:
a ridge regression of the lines' log-odds on home court and team strength, with
recent games counting most. A line also reflects who was out and who was tired
that day, so those effects are taken off the earlier lines and put back for the
game at hand.

The effects need no second model. For one date the regression is a linear
function P of the column it is fitted to, so with roster columns C and effects g
the expected line is P(line) + (C - P(C)) g, and the best g is the least-squares
fit of line - P(line) on C - P(C) over the seasons before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HALF_LIFE = 5.0  # days for an earlier game to count half
RIDGE = 0.5  # pull of every team towards average, in games
OFFSEASON = 10.0  # days an offseason counts for
MIN_GAMES = 30  # earlier lines needed before anything is expected
# What a team's earlier lines must weigh together, in games of today: less, as in
# the first week of a season, and the game features come closer to the line.
MIN_RECENT = 1.0
MIN_EFFECT_GAMES = 300  # earlier lines needed to estimate the roster effects
ROSTER = ("impact_diff", "avail_diff", "b2b_home", "b2b_away", "rest_home", "rest_away")


def log_odds(p: pd.Series | np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _roster_columns(feats: pd.DataFrame) -> np.ndarray:
    """Home minus away: player impact, availability, second night in a row,
    days of rest (up to four)."""
    f = feats[list(ROSTER)].astype(float).fillna(0.0)
    return np.column_stack(
        [
            f["impact_diff"],
            f["avail_diff"],
            f["b2b_home"] - f["b2b_away"],
            f["rest_home"].clip(0, 4) - f["rest_away"].clip(0, 4),
        ]
    )


def _from_earlier_dates(
    feats: pd.DataFrame, columns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """P of each column: for every game, what the games dated before it make of
    it. ``columns``' first one is the line (NaN where there is none; those games
    teach nothing). NaN where too few games came before. Also what the earlier
    lines of the game's less-known team weigh together."""
    teams = {t: i for i, t in enumerate(sorted({*feats["home_id"], *feats["away_id"]}))}
    n, k = len(feats), len(teams)
    x = np.zeros((n, k + 1))
    x[:, k] = 1.0 - feats["neutral"].astype(float)  # home court
    x[np.arange(n), feats["home_id"].map(teams)] += 1
    x[np.arange(n), feats["away_id"].map(teams)] -= 1
    penalty = np.diag(np.r_[np.full(k, RIDGE), 1e-6])
    known = ~np.isnan(columns[:, 0])
    y = np.nan_to_num(columns)
    season = feats["season"].to_numpy()
    day = pd.to_datetime(feats["date"]).to_numpy().astype("datetime64[D]").astype(int)
    first = {s: day[season == s].min() for s in np.unique(season)}
    last = {s: day[season == s].max() for s in np.unique(season)}

    out = np.full(columns.shape, np.nan)
    recent = np.zeros(n)
    for d in np.unique(day):
        now = np.flatnonzero(day == d)
        s = season[now[0]]
        past = np.flatnonzero(known & (day < d) & ((season == s) | (season == s - 1)))
        if len(past) < MIN_GAMES:
            continue
        age = np.where(
            season[past] == s,
            d - day[past],
            d - first[s] + OFFSEASON + last.get(s - 1, 0) - day[past],
        )
        weight = 0.5 ** (age / HALF_LIFE)
        weighted = x[past] * weight[:, None]
        fit = np.linalg.solve(x[past].T @ weighted + penalty, weighted.T @ y[past])
        out[now] = x[now] @ fit
        known_for = np.abs(x[past, :k]).T @ weight
        recent[now] = np.where(x[now, :k] != 0, known_for, np.inf).min(axis=1)
    return out, recent


def expected_line(feats: pd.DataFrame, lines: pd.Series) -> pd.Series:
    """Log-odds of the home team that the line of each game in ``feats`` should
    show, indexed as ``feats``. NaN where a team has too few recent lines.

    ``lines`` maps game ids to the lines' home win chances: closing lines of
    finished games, and the current line of a game still to come. A game's own
    line, and any from its date or later, never enters its value.
    """
    line = feats["game_id"].map(lines).astype(float).to_numpy()
    line = np.where(np.isnan(line), np.nan, log_odds(np.nan_to_num(line, nan=0.5)))
    roster = _roster_columns(feats)
    p, recent = _from_earlier_dates(feats, np.column_stack([line, roster]))
    line_left, roster_left = line - p[:, 0], roster - p[:, 1:]

    season = feats["season"].to_numpy()
    out = np.full(len(feats), np.nan)
    for s in np.unique(season):
        before = (season < s) & np.isfinite(line_left)
        effects = np.zeros(roster.shape[1])
        if before.sum() >= MIN_EFFECT_GAMES:
            effects = np.linalg.lstsq(
                roster_left[before], line_left[before], rcond=None
            )[0]
        now = season == s
        out[now] = p[now, 0] + roster_left[now] @ effects
    return pd.Series(np.where(recent >= MIN_RECENT, out, np.nan), index=feats.index)
