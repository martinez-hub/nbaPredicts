from __future__ import annotations

import numpy as np
import pandas as pd

from nbapredicts.collect import Store
from nbapredicts.pipeline import (
    MODEL_FEATURES,
    _clean,
    log_predictions,
    select_upcoming,
    track_record,
)
from tests.conftest import make_league


def schedule(starts: list[str], status: str = "scheduled") -> pd.DataFrame:
    start = pd.to_datetime(starts, utc=True)
    return pd.DataFrame(
        {
            "game_id": [str(i) for i in range(len(starts))],
            "start": start,
            "date": start.tz_convert("America/New_York").date,
            "status": status,
        }
    )


def test_upcoming_window_is_three_eastern_days():
    now = pd.Timestamp("2026-10-27T14:00Z")  # 10:00 ET on the 27th
    games = schedule(
        [
            "2026-10-27T23:30Z",  # tonight
            "2026-10-29T02:00Z",  # 10 PM ET on the 28th
            "2026-10-30T03:30Z",  # 11:30 PM ET on the 29th: still day three
            "2026-10-30T23:00Z",  # the 30th: outside
        ]
    )
    assert select_upcoming(games, now)["game_id"].tolist() == ["0", "1", "2"]


def test_upcoming_falls_back_to_the_next_games_between_slates():
    now = pd.Timestamp("2027-02-13T14:00Z")  # All-Star break
    games = schedule([f"2027-02-{d}T00:30Z" for d in range(19, 21)])
    assert len(select_upcoming(games, now)) == 2


def test_track_record_scores_pre_tip_predictions():
    games = schedule(["2026-10-25T23:30Z", "2026-10-26T23:30Z"], status="final")
    games["home_pts"] = [110.0, 100.0]
    games["away_pts"] = [100.0, 104.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1"],
            "season": [2027, 2027],
            "start": games["start"],
            "home_id": ["a", "b"],
            "away_id": ["b", "a"],
            "p_home": [0.7, 0.6],
            "pred_home_pts": [112.0, 108.0],
            "pred_away_pts": [104.0, 101.0],
        }
    )
    record, results = track_record(
        preds,
        pd.DataFrame(),
        games,
        pd.DataFrame(),
        2027,
        pd.Timestamp("2026-10-27T12:00Z"),
    )
    assert record["n"] == 2 and record["correct"] == 1
    assert np.isclose(record["brier"], ((0.7 - 1) ** 2 + (0.6 - 0) ** 2) / 2)
    assert record["team_pts_mae"] == (2 + 4 + 8 + 3) / 4
    assert "team_pts_mae_tfm" not in record
    assert [r["correct"] for r in results] == [False, True]  # newest first


def test_track_record_scores_timesfm_points_on_rows_that_log_them():
    games = schedule(
        ["2026-10-24T23:30Z", "2026-10-25T23:30Z", "2026-10-26T23:30Z"],
        status="final",
    )
    games["home_pts"] = [110.0, 100.0, 90.0]
    games["away_pts"] = [100.0, 104.0, 95.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1", "2"],
            "season": [2027] * 3,
            "start": games["start"],
            "home_id": ["a", "b", "a"],
            "away_id": ["b", "a", "b"],
            "p_home": [0.7, 0.6, 0.4],
            "pred_home_pts": [112.0, 108.0, 91.0],
            "pred_away_pts": [104.0, 101.0, 99.0],
            "tfm_home_pts": [111.0, 98.0, np.nan],
            "tfm_away_pts": [106.0, 103.0, 97.0],
        }
    )
    record, _ = track_record(
        preds,
        pd.DataFrame(),
        games,
        pd.DataFrame(),
        2027,
        pd.Timestamp("2026-10-27T12:00Z"),
    )
    assert record["team_pts_mae"] == (2 + 4 + 8 + 3 + 1 + 4) / 6
    # Only the two games that log TimesFM's own points on both sides.
    assert record["team_pts_n_split"] == 2
    assert record["team_pts_mae_tfm"] == (1 + 6 + 2 + 1) / 4
    assert record["team_pts_mae_split"] == (2 + 4 + 8 + 3) / 4


def test_clean_drops_nan_and_numpy_types():
    out = _clean(
        {
            "a": np.float32(0.5),
            "b": float("nan"),
            "c": [np.int64(3)],
            "d": np.bool_(True),
        }
    )
    assert out == {"a": 0.5, "b": None, "c": [3], "d": True}


def test_clean_rounds_floats_and_drops_infinities():
    cases = {
        "py": (1.234567, 1.2346),
        "f64": (np.float64(1.234567), 1.2346),
        "f32": (np.float32(0.123456), 0.1235),
        "inf": (float("inf"), None),
        "-inf": (-np.inf, None),
        "nan64": (np.float64("nan"), None),
        "-inf32": (np.float32("-inf"), None),
        "i32": (np.int32(-2), -2),
        "int": (7, 7),
        "str": ("x", "x"),
        "none": (None, None),
        "bool": (True, True),
    }
    out = _clean({k: v for k, (v, _) in cases.items()})
    assert out == {k: want for k, (_, want) in cases.items()}
    assert {k: type(out[k]) for k in ("py", "f64", "f32", "i32", "bool")} == {
        "py": float,
        "f64": float,
        "f32": float,
        "i32": int,
        "bool": bool,
    }


def test_track_record_compares_with_the_market_on_the_same_games():
    games = schedule(
        ["2026-10-25T23:30Z", "2026-10-26T23:30Z", "2026-10-26T23:45Z"], status="final"
    )
    games["home_pts"] = [110.0, 100.0, 99.0]
    games["away_pts"] = [100.0, 104.0, 90.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1", "2"],
            "season": [2027] * 3,
            "start": games["start"],
            "home_id": ["a", "b", "c"],
            "away_id": ["b", "a", "d"],
            "p_home": [0.7, 0.6, 0.4],
            "p_market": [0.8, 0.3, np.nan],  # no line for the third game
            "pred_home_pts": [112.0, 108.0, 100.0],
            "pred_away_pts": [104.0, 101.0, 101.0],
        }
    )
    record, _ = track_record(
        preds,
        pd.DataFrame(),
        games,
        pd.DataFrame(),
        2027,
        pd.Timestamp("2026-10-27T12:00Z"),
    )
    vs = record["vs_market"]
    assert vs["n"] == 2
    assert vs["equine_correct"] == 1 and vs["market_correct"] == 2
    assert np.isclose(vs["market_brier"], ((0.8 - 1) ** 2 + 0.3**2) / 2)


def test_track_record_separates_backfilled_predictions():
    games = schedule(
        ["2026-10-24T23:30Z", "2026-10-25T23:30Z", "2026-10-26T23:30Z"],
        status="final",
    )
    games["home_pts"] = [110.0, 100.0, 99.0]
    games["away_pts"] = [100.0, 104.0, 90.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1", "2"],
            "season": [2027] * 3,
            "start": games["start"],
            "home_id": ["a", "b", "c"],
            "away_id": ["b", "c", "a"],
            "p_home": [0.7, 0.6, 0.4],
            "pred_home_pts": [112.0, 108.0, 100.0],
            "pred_away_pts": [104.0, 101.0, 101.0],
            # As read back from the CSV: rows without the flag are NaN.
            "backfilled": [True, True, np.nan],
        }
    )
    record, results = track_record(
        preds,
        pd.DataFrame(),
        games,
        pd.DataFrame(),
        2027,
        pd.Timestamp("2026-10-27T12:00Z"),
    )
    assert record["n"] == 3 and record["correct"] == 1
    assert record["backfilled"] == 2
    assert record["before_tipoff"] == {"n": 1, "correct": 0}
    assert [r["backfilled"] for r in results] == [False, True, True]


def test_first_pick_with_a_line_survives_later_runs():
    from nbapredicts.pipeline import with_first_line

    def run(at: str, p_home: list[float], p_market: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_id": ["0", "1"],
                "predicted_at": [at] * 2,
                "p_home": p_home,
                "p_market": p_market,
            }
        )

    # Morning: a line for game 0 only.
    first = with_first_line(
        run("2026-11-01T10:00:00Z", [0.6, 0.5], [0.55, np.nan]), pd.DataFrame()
    )
    assert first["first_line_at"].tolist()[0] == "2026-11-01T10:00:00Z"
    assert np.isnan(first["first_line_p_home"].iloc[1])
    # Evening: both have lines; game 0 keeps its morning pick and line.
    later = with_first_line(
        run("2026-11-01T23:00:00Z", [0.7, 0.4], [0.65, 0.45]), first
    )
    assert later["first_line_p_home"].tolist() == [0.6, 0.4]
    assert later["first_line_p_market"].tolist() == [0.55, 0.45]
    assert later["first_line_at"].tolist() == [
        "2026-11-01T10:00:00Z",
        "2026-11-01T23:00:00Z",
    ]


def test_track_record_grades_the_early_pick_against_the_line_then():
    games = schedule(["2026-10-25T23:30Z", "2026-10-26T23:30Z"], status="final")
    games["home_pts"] = [110.0, 100.0]
    games["away_pts"] = [100.0, 104.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1"],
            "season": [2027] * 2,
            "start": games["start"],
            "home_id": ["a", "b"],
            "away_id": ["b", "a"],
            "p_home": [0.7, 0.4],
            "p_market": [0.68, 0.42],
            "pred_home_pts": [112.0, 100.0],
            "pred_away_pts": [104.0, 101.0],
            "first_line_at": ["2026-10-25T11:30:00Z", "2026-10-26T13:30:00Z"],
            "first_line_p_home": [0.65, 0.45],
            "first_line_p_market": [0.6, 0.5],
        }
    )
    odds = pd.DataFrame({"game_id": ["0", "1"], "p_close": [0.66, 0.4]})
    record, _ = track_record(
        preds,
        pd.DataFrame(),
        games,
        pd.DataFrame(),
        2027,
        pd.Timestamp("2026-10-27T12:00Z"),
        odds=odds,
    )
    early = record["early"]
    assert early["n"] == 2 and early["hours_before"] == 11.0
    assert np.isclose(early["pick_brier"], (0.35**2 + 0.45**2) / 2)
    assert np.isclose(early["line_brier"], (0.4**2 + 0.5**2) / 2)
    # Game 0: pick above the line, line rose. Game 1: pick below, line fell.
    assert early["moved_toward"] == 2 and early["moved_n"] == 2
    assert np.isclose(early["clv"], (0.06 + 0.1) / 2)
    gap = record["vs_market"]["brier_gap"]
    assert gap[1] <= gap[0] <= gap[2]


def test_first_line_survives_a_slate_with_no_earlier_picks():
    from nbapredicts.pipeline import with_first_line

    # Earlier games carry first picks; none of this run's games do yet.
    old = pd.DataFrame(
        {
            "game_id": ["0"],
            "first_line_at": ["2026-11-01T10:00:00Z"],
            "first_line_p_home": [0.6],
            "first_line_p_market": [0.55],
        }
    ).astype({"first_line_at": "str"})
    new = pd.DataFrame(
        {
            "game_id": ["7", "8"],
            "predicted_at": ["2026-11-14T17:00:00Z"] * 2,
            "p_home": [0.6, 0.5],
            "p_market": [0.58, np.nan],
        }
    )
    out = with_first_line(new, old)
    assert out["first_line_at"].tolist()[0] == "2026-11-14T17:00:00Z"
    assert out["first_line_p_market"].tolist()[0] == 0.58
    assert pd.isna(out["first_line_at"].iloc[1])


def test_first_line_survives_a_slate_with_no_lines_at_all():
    from nbapredicts.pipeline import with_first_line

    # No line posted for any game yet: p_market is all missing, stored as
    # objects, the way pd.DataFrame(pred_rows) builds it.
    new = pd.DataFrame(
        {
            "game_id": ["7", "8"],
            "predicted_at": ["2026-11-15T01:15:00Z"] * 2,
            "p_home": [0.6, 0.5],
            "p_market": [None, None],
        }
    )
    old = pd.DataFrame(
        {
            "game_id": ["0"],
            "first_line_at": ["2026-11-01T10:00:00Z"],
            "first_line_p_home": [0.6],
            "first_line_p_market": [0.55],
        }
    )
    for previous in (old, pd.DataFrame()):
        out = with_first_line(new, previous)
        assert out["first_line_at"].isna().all()
        assert out["first_line_p_market"].isna().all()


def test_upcoming_window_counts_calendar_days_across_the_fall_back_change():
    # 00:30 EDT on Oct 31; clocks fall back on Nov 1, a 25-hour day.
    now = pd.Timestamp("2026-10-31T04:30Z")
    games = schedule(
        [
            "2026-10-31T23:00Z",  # Oct 31
            "2026-11-01T23:00Z",  # Nov 1
            "2026-11-03T00:00Z",  # 7 PM EST on Nov 2: day three
        ]
    )
    assert select_upcoming(games, now)["game_id"].tolist() == ["0", "1", "2"]


def test_upcoming_window_counts_calendar_days_across_the_spring_forward_change():
    # 11:30 PM EST on Mar 12; clocks spring forward on Mar 14, a 23-hour day.
    now = pd.Timestamp("2027-03-13T04:30Z")
    games = schedule(
        [
            "2027-03-14T00:00Z",  # 7 PM EST on Mar 13
            "2027-03-14T23:00Z",  # Mar 14: day three
            "2027-03-15T23:00Z",  # Mar 15: outside
        ]
    )
    assert select_upcoming(games, now)["game_id"].tolist() == ["0", "1"]


def test_recent_results_count_calendar_days_across_a_dst_change():
    games = schedule(["2026-10-26T23:30Z", "2026-10-27T23:30Z"], status="final")
    games["home_pts"] = [110.0, 100.0]
    games["away_pts"] = [100.0, 104.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1"],
            "season": [2027] * 2,
            "start": games["start"],
            "home_id": ["a", "b"],
            "away_id": ["b", "a"],
            "p_home": [0.7, 0.6],
            "pred_home_pts": [112.0, 108.0],
            "pred_away_pts": [104.0, 101.0],
        }
    )
    # 11:30 PM EST on Nov 2, the day after clocks fell back: seven calendar
    # days back is Oct 26.
    _, results = track_record(
        preds,
        pd.DataFrame(),
        games,
        pd.DataFrame(),
        2027,
        pd.Timestamp("2026-11-03T04:30Z"),
    )
    assert [r["game_id"] for r in results] == ["1", "0"]


def _scored_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = schedule(["2026-10-25T23:30Z", "2026-10-26T23:30Z"], status="final")
    games["home_pts"] = [110.0, 100.0]
    games["away_pts"] = [100.0, 104.0]
    preds = pd.DataFrame(
        {
            "game_id": ["0", "1"],
            "season": [2027] * 2,
            "start": games["start"],
            "home_id": ["h", "h"],
            "away_id": ["v", "v"],
            "p_home": [0.7, 0.6],
            "pred_home_pts": [112.0, 108.0],
            "pred_away_pts": [104.0, 101.0],
        }
    )
    return games, preds


def _player_box(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [r[0] for r in rows],
            "athlete_id": [r[1] for r in rows],
            "dnp": False,
            "pts": [r[2] for r in rows],
            "reb": 5.0,
            "ast": 3.0,
            "fg3m": 1.0,
        }
    )


def _player_preds(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [r[0] for r in rows],
            "season": 2027,
            "athlete_id": [r[1] for r in rows],
            "predicted_at": [r[2] for r in rows],
            "pts": [r[3] for r in rows],
            "reb": 5.0,
            "ast": 3.0,
            "fg3m": 1.0,
        }
    )


def test_track_record_scores_only_each_games_last_run_of_player_lines():
    games, preds = _scored_games()
    box = _player_box([("0", "a", 20.0), ("0", "b", 10.0), ("1", "c", 8.0)])
    # Game 0: the first run listed a and b, the last run only a. b's row is
    # left over from the first run and is not a prediction that stood.
    player_preds = _player_preds(
        [
            ("0", "b", "2026-10-25T10:00:00Z", 4.0),
            ("0", "a", "2026-10-25T22:00:00Z", 18.0),
            ("1", "c", "2026-10-26T22:00:00Z", 11.0),
        ]
    )
    record, _ = track_record(
        preds, player_preds, games, box, 2027, pd.Timestamp("2026-10-27T12:00Z")
    )
    assert record["player_n"] == 2
    assert np.isclose(record["player_mae"]["pts"], (2.0 + 3.0) / 2)


def test_track_record_player_scores_on_a_log_with_one_run_per_game():
    games, preds = _scored_games()
    box = _player_box([("0", "a", 20.0), ("0", "b", 10.0), ("1", "c", 8.0)])
    player_preds = _player_preds(
        [
            ("0", "a", "2026-10-25T22:00:00Z", 18.0),
            ("0", "b", "2026-10-25T22:00:00Z", 4.0),
            ("1", "c", "2026-10-26T22:00:00Z", 11.0),
        ]
    )
    record, _ = track_record(
        preds, player_preds, games, box, 2027, pd.Timestamp("2026-10-27T12:00Z")
    )
    assert record["player_n"] == 3
    assert np.isclose(record["player_mae"]["pts"], (2.0 + 6.0 + 3.0) / 3)
    assert record["player_mae"]["reb"] == 0.0


def _player_run(at: str, rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [g for g, _ in rows],
            "season": 2027,
            "athlete_id": [a for _, a in rows],
            "predicted_at": at,
            "pts": 10.0,
        }
    )


def _logged(store) -> list[tuple[str, str, str]]:
    df = store.load("player_predictions")
    return sorted(zip(df["game_id"], df["athlete_id"], df["predicted_at"], strict=True))


def test_player_log_replaces_a_games_whole_row_set(tmp_path):
    from nbapredicts.collect import Store
    from nbapredicts.pipeline import log_predictions

    store = Store(tmp_path)
    games = pd.DataFrame(
        {"game_id": ["1", "2"], "status": "scheduled", "season": [2027] * 2}
    )
    first = _player_run("t1", [("1", "a"), ("1", "b"), ("2", "c")])
    log_predictions(store, "player_predictions", first, games)
    second = _player_run("t2", [("1", "a"), ("2", "c")])
    log_predictions(store, "player_predictions", second, games)
    assert _logged(store) == [("1", "a", "t2"), ("2", "c", "t2")]


def test_player_log_keeps_a_started_games_rows(tmp_path):
    from nbapredicts.collect import Store
    from nbapredicts.pipeline import log_predictions

    store = Store(tmp_path)
    games = pd.DataFrame(
        {"game_id": ["1", "2"], "status": "scheduled", "season": [2027] * 2}
    )
    first = _player_run("t1", [("1", "a"), ("1", "b"), ("2", "c"), ("2", "d")])
    log_predictions(store, "player_predictions", first, games)
    games.loc[games["game_id"] == "1", "status"] = "in"
    second = _player_run("t2", [("1", "a"), ("2", "c")])
    log_predictions(store, "player_predictions", second, games)
    assert _logged(store) == [("1", "a", "t1"), ("1", "b", "t1"), ("2", "c", "t2")]


def test_game_log_keeps_earlier_rows_first_in_their_order(tmp_path):
    from nbapredicts.collect import Store
    from nbapredicts.pipeline import log_predictions

    store = Store(tmp_path)
    games = pd.DataFrame(
        {"game_id": ["1", "2", "3"], "status": "scheduled", "season": [2027] * 3}
    )
    first = pd.DataFrame(
        {"game_id": ["1", "2", "3"], "season": [2027] * 3, "p_home": [0.6, 0.5, 0.4]}
    )
    log_predictions(store, "predictions", first, games)
    second = pd.DataFrame({"game_id": ["2"], "season": [2027], "p_home": [0.9]})
    out = log_predictions(store, "predictions", second, games)
    assert out["game_id"].tolist() == ["1", "3", "2"]
    assert store.load("predictions")["p_home"].tolist() == [0.6, 0.4, 0.9]


def test_prediction_log_freezes_started_games(tmp_path):
    store = Store(tmp_path)
    games = pd.DataFrame(
        {
            "game_id": ["1", "2"],
            "status": ["scheduled", "scheduled"],
            "season": [2027] * 2,
        }
    )
    first = pd.DataFrame(
        {"game_id": ["1", "2"], "season": [2027] * 2, "p_home": [0.6, 0.4]}
    )
    log_predictions(store, "predictions", first, games)

    games.loc[games["game_id"] == "1", "status"] = "final"
    second = pd.DataFrame(
        {"game_id": ["1", "2"], "season": [2027] * 2, "p_home": [0.9, 0.1]}
    )
    log_predictions(store, "predictions", second, games)

    logged = store.load("predictions").set_index("game_id")["p_home"]
    assert logged["1"] == 0.6  # started: kept the pre-tip prediction
    assert logged["2"] == 0.1  # not started: refreshed


def test_prediction_log_ignores_an_empty_slate(tmp_path):
    store = Store(tmp_path)
    games = pd.DataFrame({"game_id": ["1"], "status": ["final"], "season": [2027]})
    out = log_predictions(store, "predictions", pd.DataFrame(), games)
    assert out.empty


class _OddsClient:
    """ESPN's core odds endpoint: one sportsbook line for ``lines``, none
    for any other game."""

    def __init__(self, lines: set[str]) -> None:
        self.lines = lines
        self.asked: list[str] = []

    def get_url(self, url: str, **params) -> dict:
        gid = url.split("/events/")[1].split("/")[0]
        self.asked.append(gid)
        if gid not in self.lines:
            return {"items": []}
        return {
            "items": [
                {
                    "provider": {"name": "Book"},
                    "homeTeamOdds": {"moneyLine": -150},
                    "awayTeamOdds": {"moneyLine": 130},
                }
            ]
        }


def _odds_store(path) -> tuple[pd.DataFrame, object]:
    from nbapredicts.collect import Store

    store = Store(path)
    games = schedule(
        [
            "2026-03-01T00:00Z",  # a: last season, ESPN has no line
            "2026-11-01T00:00Z",  # b: has its line
            "2026-11-20T00:00Z",  # c: no line stored yet
            "2026-12-19T00:00Z",  # d: the latest final, refetched for the close
            "2026-12-21T00:00Z",  # e: scheduled
        ],
        status="final",
    )
    games["game_id"] = list("abcde")
    games["season"] = [2026, 2027, 2027, 2027, 2027]
    games.loc[games["game_id"] == "e", "status"] = "scheduled"
    store.save(
        "odds",
        pd.DataFrame(
            {
                "game_id": ["b", "d"],
                "season": [2027, 2027],
                "books": [3, 3],
                "p_close": [0.6, 0.55],
            }
        ),
    )
    return games, store


NOW = pd.Timestamp("2026-12-20T12:00Z")


def test_odds_fill_earlier_gaps_and_skip_games_checked_without_a_line(tmp_path):
    from nbapredicts.pipeline import update_season_odds

    games, store = _odds_store(tmp_path)
    first = _OddsClient({"d"})  # c has no line yet either
    update_season_odds(store, first, games, 2027, NOW)
    assert sorted(first.asked) == ["a", "c", "d"]
    # Six hours on: only the latest final, for its close.
    again = _OddsClient({"d"})
    update_season_odds(store, again, games, 2027, NOW + pd.Timedelta(hours=6))
    assert again.asked == ["d"]
    # A week on, the games found without a line are asked again.
    later = _OddsClient({"c", "d"})
    update_season_odds(store, later, games, 2027, NOW + pd.Timedelta(days=8))
    assert sorted(later.asked) == ["a", "c", "d"]
    assert sorted(store.load("odds")["game_id"]) == ["b", "c", "d"]


def test_odds_for_games_with_a_line_match_the_every_season_update(tmp_path):
    from nbapredicts.pipeline import update_odds, update_season_odds

    lines = {"a", "c", "d"}  # the earlier season's gap has a line now
    games, one = _odds_store(tmp_path / "one")
    update_season_odds(one, _OddsClient(lines), games, 2027, NOW)
    _, every = _odds_store(tmp_path / "every")
    update_odds(every, _OddsClient(lines), games)
    pd.testing.assert_frame_equal(one.load("odds"), every.load("odds"))


def test_earlier_season_gaps_are_asked_a_few_per_run(tmp_path, monkeypatch):
    from nbapredicts import pipeline

    monkeypatch.setattr(pipeline, "NO_LINE_MAX", 2)
    games, store = _odds_store(tmp_path)
    more = games[games["game_id"] == "a"].copy()
    more = pd.concat([more] * 3, ignore_index=True)
    more["game_id"] = ["f", "g", "h"]
    more["start"] += pd.to_timedelta([1, 2, 3], unit="D")
    games = pd.concat([games, more], ignore_index=True)
    first = _OddsClient({"d"})
    pipeline.update_season_odds(store, first, games, 2027, NOW)
    assert sorted(first.asked) == ["c", "d", "g", "h"]  # the two newest gaps
    again = _OddsClient({"d"})
    pipeline.update_season_odds(store, again, games, 2027, NOW + pd.Timedelta(hours=6))
    assert sorted(again.asked) == ["a", "d", "f"]


def test_odds_for_a_season_with_no_finals_yet(tmp_path):
    from nbapredicts.pipeline import update_season_odds

    games, store = _odds_store(tmp_path)
    games.loc[games["season"] == 2027, "status"] = "scheduled"
    client = _OddsClient(set())
    assert update_season_odds(store, client, games, 2027, NOW) == 1
    assert client.asked == ["a"]
    again = _OddsClient(set())
    later = NOW + pd.Timedelta(hours=6)
    assert update_season_odds(store, again, games, 2027, later) == 0
    assert again.asked == []


def test_games_still_scheduled_long_after_their_start_are_flagged():
    from nbapredicts.pipeline import stale_games

    now = pd.Timestamp("2026-12-20T15:00Z")
    games = schedule(
        [
            "2026-12-18T00:30Z",  # final
            "2026-12-19T00:30Z",  # 38.5 h ago and still scheduled
            "2026-12-20T07:30Z",  # 7.5 h ago: may still be finishing
            "2026-12-20T23:00Z",  # tonight
        ]
    )
    games["season"] = 2027
    games.loc[games["game_id"] == "0", "status"] = "final"
    assert stale_games(games, now, 2027) == ["1"]
    assert stale_games(games[games["game_id"] != "1"], now, 2027) == []
    # An earlier season's leftover cannot be refreshed by the current-season
    # collection, so it is not flagged.
    games.loc[games["game_id"] == "1", "season"] = 2026
    assert stale_games(games, now, 2027) == []


def test_roster_sources_name_where_each_teams_roster_came_from():
    from nbapredicts.pipeline import roster_sources

    rosters = pd.DataFrame({"team_id": ["1", "1", "2"], "athlete_id": ["a", "b", "c"]})
    assert roster_sources(["2"], rosters) == {"1": "espn", "2": "box_score"}
    assert roster_sources([], rosters) == {"1": "espn", "2": "espn"}


def test_roster_requests_that_fail_are_named():
    from nbapredicts.espn import ESPNError, fetch_rosters

    class Client:
        def get(self, path: str, **params) -> dict:
            if path == "teams/2/roster":
                raise ESPNError("HTTP 503")
            if path == "teams/3/roster":
                return {"athletes": []}  # an answer with nobody on it
            return {"athletes": [{"id": 7, "displayName": "Al Roe"}]}

    rows, failed = fetch_rosters(Client(), ["1", "2", "3"])
    assert failed == ["2", "3"]
    assert rows == [{"team_id": "1", "athlete_id": "7", "name": "Al Roe"}]


def test_warnings_print_as_actions_annotations(capsys):
    from nbapredicts.pipeline import _warn

    _warn("two games are stale")
    assert capsys.readouterr().out == "::warning::two games are stale\n"


class _TeamsClient:
    def __init__(self, ids: list[str], fail: bool = False) -> None:
        self.ids, self.fail, self.calls = ids, fail, 0

    def teams(self) -> list[dict]:
        from nbapredicts.espn import ESPNError

        self.calls += 1
        if self.fail:
            raise ESPNError("HTTP 503")
        return [
            {
                "id": i,
                "abbreviation": f"T{i}",
                "displayName": f"Team {i}",
                "name": f"T{i}",
                "color": "112233",
            }
            for i in self.ids
        ]


def _teams_file(path) -> object:
    import json

    file = path / "teams.json"
    teams = {
        i: {"abbr": f"T{i}", "name": f"Team {i}", "short": f"T{i}", "color": "#112233"}
        for i in ("1", "2")
    }
    file.write_text(json.dumps(teams))
    return file


def _team_games(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"home_id": [h for h, _ in pairs], "away_id": [a for _, a in pairs]}
    )


def test_teams_are_refetched_when_a_game_names_an_unknown_team(tmp_path):
    import json

    from nbapredicts.pipeline import load_teams

    file = _teams_file(tmp_path)
    # ESPN's list has the new team 3 and, this time, lacks team 1.
    client = _TeamsClient(["2", "3"])
    teams = load_teams(client, file, _team_games([("1", "2"), ("3", "1")]))
    assert sorted(teams) == ["1", "2", "3"]
    assert sorted(json.loads(file.read_text())) == ["1", "2", "3"]


def test_teams_file_is_used_when_every_team_is_known(tmp_path):
    import json

    from nbapredicts.pipeline import load_teams

    file = _teams_file(tmp_path)
    client = _TeamsClient(["1", "2", "3"])
    teams = load_teams(client, file, _team_games([("1", "2")]))
    assert client.calls == 0
    assert teams == json.loads(file.read_text())


def test_teams_file_is_kept_when_the_refetch_fails(tmp_path):
    from nbapredicts.pipeline import load_teams

    file = _teams_file(tmp_path)
    teams = load_teams(_TeamsClient([], fail=True), file, _team_games([("1", "3")]))
    assert sorted(teams) == ["1", "2"]


def test_teams_file_is_kept_when_the_refetch_returns_an_unexpected_body(tmp_path):
    from nbapredicts.pipeline import load_teams

    class Odd(_TeamsClient):
        def teams(self) -> list[dict]:
            return [{"id": "3"}]  # no abbreviation or names

    file = _teams_file(tmp_path)
    teams = load_teams(Odd([]), file, _team_games([("1", "3")]))
    assert sorted(teams) == ["1", "2"]


def test_track_record_keeps_unstamped_games_and_drops_unstamped_leftovers():
    games, preds = _scored_games()
    box = _player_box(
        [("0", "a", 20.0), ("0", "b", 10.0), ("1", "c", 8.0), ("1", "d", 5.0)]
    )
    player_preds = _player_preds(
        [
            # Game 0: no row has a stamp, so all of them count.
            ("0", "a", np.nan, 18.0),
            ("0", "b", np.nan, 4.0),
            # Game 1: a row without a stamp beside a stamped run counts as
            # an earlier run and is dropped.
            ("1", "c", "2026-10-26T22:00:00Z", 11.0),
            ("1", "d", np.nan, 0.0),
        ]
    )
    record, _ = track_record(
        preds, player_preds, games, box, 2027, pd.Timestamp("2026-10-27T12:00Z")
    )
    assert record["player_n"] == 3
    assert np.isclose(record["player_mae"]["pts"], (2.0 + 6.0 + 3.0) / 3)


def test_teams_ignore_missing_ids_and_other_seasons(tmp_path):
    from nbapredicts.pipeline import load_teams

    file = _teams_file(tmp_path)
    client = _TeamsClient(["1", "2", "9"])
    games = pd.DataFrame(
        {
            "home_id": ["1", np.nan, "9"],
            "away_id": ["2", "2", "1"],
            "season": [2027, 2027, 2026],
        }
    )
    teams = load_teams(client, file, games, 2027)
    assert client.calls == 0
    assert sorted(teams) == ["1", "2"]


def test_odds_on_a_store_with_no_lines_yet(tmp_path):
    from nbapredicts.collect import Store
    from nbapredicts.pipeline import update_season_odds

    games, _ = _odds_store(tmp_path / "unused")
    store = Store(tmp_path / "empty")
    client = _OddsClient(set())
    assert update_season_odds(store, client, games, 2027, NOW) == 4
    assert sorted(store.load("odds_no_line")["game_id"]) == ["a", "b", "c", "d"]


def test_odds_requests_that_fail_are_not_noted_as_without_a_line(tmp_path):
    from nbapredicts.espn import ESPNError
    from nbapredicts.pipeline import update_season_odds

    class Down(_OddsClient):
        def get_url(self, url: str, **params) -> dict:
            if "/events/a/" in url:
                self.asked.append("a")
                raise ESPNError("HTTP 503")
            return super().get_url(url, **params)

    games, store = _odds_store(tmp_path)
    update_season_odds(store, Down({"d"}), games, 2027, NOW)
    assert sorted(store.load("odds_no_line")["game_id"]) == ["c"]
    again = _OddsClient({"d"})
    update_season_odds(store, again, games, 2027, NOW + pd.Timedelta(hours=6))
    assert sorted(again.asked) == ["a", "d"]


def test_the_public_win_model_block_names_no_library():
    from nbapredicts.pipeline import winner_info
    from nbapredicts.winner import WinnerConfig

    info = winner_info(WinnerConfig(hidden=(32,), emb_dim=16), 900, 400, 3, 12)
    # The predictions page reads embedding, mirrored, features, trained_on,
    # stacked and early; nothing that names or pins the library is published.
    assert list(info) == [
        "embedding",
        "mirrored",
        "features",
        "trained_on",
        "stacked",
        "early",
        "epochs",
    ]
    widths = f"{len(MODEL_FEATURES) + 1}→32→16"
    assert info["embedding"] == "spectrally normalized residual layers, " + widths
    assert info["mirrored"] is True and info["features"] == MODEL_FEATURES
    assert (info["trained_on"], info["epochs"]) == (900, 12)
    assert info["stacked"] == {
        "inputs": ["betting line log-odds", "feature model log-odds"],
        "embedding": "MLP 2→8→4",
        "trained_on": 400,
        "games_using_line": 3,
    }


NO_REPORTS = pd.DataFrame(columns=["team", "player", "status", "day"])
NO_STINTS = pd.DataFrame()


def _teams(games: pd.DataFrame) -> dict[str, dict[str, str]]:
    return {t: {"name": f"Team {t}"} for t in games["home_id"].unique()}


def _model_features(games, team_box, player_box) -> pd.DataFrame:
    """The win model's inputs for a league's finals, by game."""
    from nbapredicts.features import player_values
    from nbapredicts.pipeline import model_features

    _, feats = model_features(
        games,
        team_box,
        player_box,
        NO_STINTS,
        player_values(player_box, games),
        NO_REPORTS,
        _teams(games),
    )
    return feats.set_index("game_id")


def test_model_features_with_every_box_score_is_the_plain_chain():
    from nbapredicts import features as f
    from nbapredicts import impact as i
    from nbapredicts.pipeline import model_features

    games, team_box, player_box = make_league(n_days=100)
    last = games["start"].max()
    unplayed = games["start"] == last
    games.loc[unplayed, "status"] = "scheduled"
    games.loc[unplayed, ["home_pts", "away_pts"]] = np.nan
    team_box = team_box[~team_box["game_id"].isin(games.loc[unplayed, "game_id"])]
    player_box = player_box[player_box["game_id"].isin(team_box["game_id"])]
    upcoming = games[unplayed]
    pv = f.player_values(player_box, games)
    rosters = f.current_rosters(pv)
    injuries = rosters.groupby("team_id").head(1).assign(status="Out", p_play=0.0)
    ids = {f"Team {t}": t for t in games["home_id"].unique()}
    tables = (games, team_box, player_box, NO_STINTS, pv, NO_REPORTS, _teams(games))

    pre = f.pregame_availability(pv, games, NO_REPORTS, ids)
    ratings = i.monthly_ratings(player_box, games)
    assert not ratings.empty
    past = i.pregame_impact(pv, player_box, games, NO_REPORTS, ids, ratings)
    live = i.live_impact(rosters, player_box, games, ratings, injuries, upcoming)

    # Finished games only, as the backfill and the backtest call it.
    state, feats = model_features(*tables)
    plain = f.team_state(games, team_box, pv, [])
    pd.testing.assert_frame_equal(state, plain, check_exact=True)
    expected = f.apply_pregame_availability(f.build_features(games, plain, []), pre)
    expected = i.apply_impact(expected, past)
    pd.testing.assert_frame_equal(feats, expected, check_exact=True)

    # With upcoming games, as the daily job calls it.
    state, feats = model_features(
        *tables, upcoming=upcoming, injuries=injuries, rosters=rosters
    )
    slate = upcoming["game_id"].tolist()
    plain = f.team_state(games, team_box, pv, slate, injuries, rosters)
    pd.testing.assert_frame_equal(state, plain, check_exact=True)
    expected = f.apply_pregame_availability(f.build_features(games, plain, slate), pre)
    expected = i.apply_impact(expected, pd.concat([past, live], ignore_index=True))
    pd.testing.assert_frame_equal(feats, expected, check_exact=True)
    coming = feats[feats["game_id"].isin(slate)]
    assert len(coming) == len(slate)
    assert coming[MODEL_FEATURES].notna().all(axis=None)


def test_model_features_count_a_final_without_a_box_score():
    games, team_box, player_box = make_league(n_days=100)
    gone = games.sort_values("start").iloc[3 * len(games) // 4]["game_id"]
    full = _model_features(games, team_box, player_box)
    feats = _model_features(
        games,
        team_box[team_box["game_id"] != gone],
        player_box[player_box["game_id"] != gone],
    )
    record = [
        "rest_home",
        "rest_away",
        "b2b_home",
        "b2b_away",
        "win10_diff",
        "season_win_diff",
        "season_games_min",
    ]
    pd.testing.assert_frame_equal(feats[record], full[record])


def test_model_features_fill_a_missing_pace_from_earlier_games():
    games, team_box, player_box = make_league(n_days=100)
    ordered = games.sort_values(["start", "game_id"])
    cut = ordered["start"].iloc[3 * len(games) // 4]
    gone = ordered.loc[ordered["start"] < cut, "game_id"].iloc[-1]
    numbers = team_box.columns.difference(
        ["game_id", "team_id", "opp_id", "is_home", "season", "pts"]
    )
    team_box = team_box.astype(dict.fromkeys(numbers, float))
    team_box.loc[team_box["game_id"] == gone, numbers] = np.nan
    base = _model_features(games, team_box, player_box)

    # Twenty more shots a side in every game from the cut onward.
    later = team_box["game_id"].isin(games.loc[games["start"] >= cut, "game_id"])
    faster = team_box.assign(fga=team_box["fga"] + 20.0 * later)
    changed = _model_features(games, faster, player_box)
    upto = ordered.loc[ordered["start"] <= cut, "game_id"]
    pd.testing.assert_frame_equal(
        changed.loc[upto, MODEL_FEATURES], base.loc[upto, MODEL_FEATURES]
    )


def test_known_lines_prefer_todays_line_and_keep_finished_games():
    from nbapredicts.pipeline import known_lines

    odds = pd.DataFrame({"game_id": ["1", "2", "2"], "p_close": [0.6, 0.3, 0.35]})
    lines = known_lines(odds, {"2": {"p_market": 0.4}, "3": {"p_market": 0.7}})
    assert lines.to_dict() == {"1": 0.6, "2": 0.4, "3": 0.7}
    assert known_lines(odds, {}).to_dict() == {"1": 0.6, "2": 0.35}


def test_each_game_gets_the_best_pick_that_can_be_made():
    from nbapredicts.pipeline import pick_games
    from nbapredicts.stack import ExpectedLineWinner, StackedWinner

    class Features:
        """Stands in for the features-only model: 0.9 for the home team."""

        def predict(self, df):
            return pd.DataFrame({"p_home": 0.9, "novelty": 0.5}, index=df.index)

    rng = np.random.default_rng(1)
    n = 400
    logit = rng.normal(size=n)
    train = pd.DataFrame(
        rng.normal(size=(n, len(MODEL_FEATURES))), columns=MODEL_FEATURES
    )
    train["season"] = 2024
    train["start"] = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    train["expected_line"] = logit
    train["p_close"] = 1 / (1 + np.exp(-logit))
    train["home_win"] = (rng.random(n) < train["p_close"]).astype(int)
    up = train.head(4).drop(columns=["p_close", "home_win"])
    up["expected_line"] = [1.5, 1.5, np.nan, -1.5]
    line = pd.Series([0.3, None, None, None], dtype=object)

    out = pick_games(up, Features(), train, line)
    assert out["basis"].tolist() == ["line", "earlier lines", "form", "earlier lines"]
    assert out["uses_line"].tolist() == [True, False, False, False]
    assert (out["p_model"] == 0.9).all() and (out["novelty"] == 0.5).all()
    stacked = StackedWinner.fit(train, features=MODEL_FEATURES)
    with_line = stacked.predict(up[:1], pd.Series([0.3]))["p_home"].item()
    early = ExpectedLineWinner.fit(train).predict(up[1:])["p_home"]
    assert out["p_home"].tolist() == [with_line, early[1], 0.9, early[3]]
    assert early[1] > 0.5 > early[3]

    # a slate with nothing to improve on, and no slate at all
    bare = up.assign(expected_line=np.nan)
    none = pd.Series([None] * 4, dtype=object)
    assert (pick_games(bare, Features(), train, none)["p_home"] == 0.9).all()
    assert pick_games(up[:0], Features(), train, none[:0]).empty
