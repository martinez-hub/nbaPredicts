"""The expected betting line: what it learns from, and what it must not see."""

import numpy as np
import pandas as pd
import pytest

from nbapredicts.line_memory import expected_line, log_odds

STRENGTH = {"A": 1.2, "B": 0.6, "C": 0.0, "D": -0.3, "E": -0.6, "F": -0.9}
HOME = 0.4


def season(year: int, days: int, seed: int = 0) -> pd.DataFrame:
    """Three games a day between six teams, with random roster columns."""
    rng = np.random.default_rng(seed + year)
    rows = []
    for k in range(days):
        teams = rng.permutation(list(STRENGTH))
        for i in range(3):
            rows.append(
                {
                    "game_id": f"{year}-{k}-{i}",
                    "season": year,
                    "date": (
                        pd.Timestamp(f"{year - 1}-11-01") + pd.Timedelta(days=k)
                    ).date(),
                    "home_id": teams[2 * i],
                    "away_id": teams[2 * i + 1],
                    "neutral": 0.0,
                    "impact_diff": rng.normal(0, 3),
                    "avail_diff": 0.0,
                    "b2b_home": 0.0,
                    "b2b_away": 0.0,
                    "rest_home": 1.0,
                    "rest_away": 1.0,
                }
            )
    return pd.DataFrame(rows)


def true_line(g: pd.DataFrame, impact: float = 0.0) -> pd.Series:
    """The lines' chances when a team is as strong as STRENGTH says and each
    point of ``impact_diff`` is worth ``impact``."""
    logit = (
        HOME * (1 - g["neutral"])
        + g["home_id"].map(STRENGTH)
        - g["away_id"].map(STRENGTH)
        + impact * g["impact_diff"]
    )
    return pd.Series((1 / (1 + np.exp(-logit))).to_numpy(), index=g["game_id"])


def test_earlier_lines_give_the_next_line():
    g = season(2020, 60)
    line = true_line(g)
    late = g.index[-30:]
    error = expected_line(g, line)[late] - log_odds(line.loc[g["game_id"]])[late]
    # the ridge pulls every team a little towards average; the lines spread over 4
    assert error.abs().max() < 0.3


def test_who_is_out_counts_once_earlier_seasons_have_shown_how_much():
    g = pd.concat([season(2020, 150), season(2021, 60)], ignore_index=True)
    line = true_line(g, impact=0.2)
    late = g.index[-30:]
    truth = pd.Series(log_odds(line.loc[g["game_id"]]), index=g.index)[late]
    assert (expected_line(g, line)[late] - truth).abs().max() < 0.2
    # the first season has no season before it to learn the effect from
    first = g.index[(g["season"] == 2020)][-30:]
    truth = pd.Series(log_odds(line.loc[g["game_id"]]), index=g.index)[first]
    assert (expected_line(g, line)[first] - truth).abs().max() > 0.4


@pytest.mark.parametrize("day", [40, 59])
def test_a_games_own_line_and_later_ones_never_enter_its_value(day):
    g = season(2020, 60)
    line = true_line(g)
    today = g["date"] == g["date"].unique()[day]
    changed = line.copy()
    changed[g.loc[g["date"] >= g.loc[today, "date"].iloc[0], "game_id"]] = 0.99
    before, after = expected_line(g, line), expected_line(g, changed)
    np.testing.assert_array_equal(before[today], after[today])
    assert before[today].notna().all()


def test_a_game_without_a_line_gets_a_value_and_teaches_nothing():
    g = season(2020, 60)
    line = true_line(g)
    gone = g["game_id"].iloc[-1]
    value = expected_line(g, line.drop(gone))
    assert np.isfinite(value.iloc[-1])
    np.testing.assert_array_equal(value, expected_line(g, line))


def test_no_value_before_enough_lines():
    g = season(2020, 60)
    value = expected_line(g, true_line(g))
    # 30 lines are known after the tenth day
    assert value[:30].isna().all() and value[30:].notna().all()


def test_no_home_court_at_a_neutral_site():
    g = season(2020, 60)
    line = true_line(g)
    moved = g.copy()
    moved.loc[g.index[-1], "neutral"] = 1.0
    drop = expected_line(g, line).iloc[-1] - expected_line(moved, line).iloc[-1]
    assert drop == pytest.approx(HOME, abs=0.1)


def test_the_last_season_carries_over():
    g = pd.concat([season(2020, 60), season(2021, 1)], ignore_index=True)
    line = true_line(g)
    opening = g.index[g["season"] == 2021]
    truth = log_odds(line.loc[g["game_id"]])[opening]
    assert np.abs(expected_line(g, line)[opening] - truth).max() < 0.25
