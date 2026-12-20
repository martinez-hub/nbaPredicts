from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nbapredicts import pipeline
from nbapredicts.injuries import combine, normalize_name, parse_report

FIXTURE = Path(__file__).parent / "fixtures" / "injury_report_2026-10-27_12_45AM.pdf"
TEAMS = json.loads((Path(__file__).parents[1] / "data" / "teams.json").read_text())


def test_parses_the_official_report():
    rows = parse_report(FIXTURE.read_bytes(), [t["name"] for t in TEAMS.values()])
    # 28, including "Harris,Tobias": the PDF often omits the space after the
    # comma, and an earlier parser silently dropped such rows.
    assert len(rows) == 28
    assert rows["status"].value_counts().to_dict() == {
        "Out": 21,
        "Questionable": 6,
        "Available": 1,
    }
    duren = rows[rows["player"] == "Duren, Jalen"].iloc[0]
    assert (duren["team"], duren["status"]) == ("Detroit Pistons", "Out")
    # A row below a team's first line still belongs to that team.
    assert rows[rows["player"] == "Saraf, Ben"].iloc[0]["team"] == "Brooklyn Nets"
    # The PDF prints "Portland  TrailBlazers"; its six players stay Portland's.
    teams = rows.groupby("team")["player"].apply(set)
    assert {"Henderson, Scoot", "Sharpe, Shaedon"} <= teams["Portland Trail Blazers"]
    assert teams["San Antonio Spurs"] == {"Quaintance, Jayden", "Harris,Tobias"}
    assert "LA Clippers" not in teams  # "LA" must not match inside other words


def test_parses_an_older_report_layout():
    # Reports to 2022-23 come out of the PDF top-down (newer ones bottom-up);
    # reading them reversed put each team's players under the next team.
    old = FIXTURE.with_name("injury_report_2022-10-18_06PM.pdf")
    rows = parse_report(old.read_bytes(), [t["name"] for t in TEAMS.values()])
    team = rows.set_index("player")["team"]
    assert team["Caruso, Alex"] == "Chicago Bulls"
    assert team["Oladipo, Victor"] == "Miami Heat"
    assert team["Williams III, Robert"] == "Boston Celtics"
    assert team["Kleber, Maxi"] == "Dallas Mavericks"
    dates = rows.set_index("player")["game_date"]
    assert dates["Iguodala, Andre"] == "2022-10-18"  # today's late game
    assert dates["Oladipo, Victor"] == "2022-10-19"  # tomorrow's


def test_names_match_across_sources():
    assert normalize_name("Butler III, Jimmy") == normalize_name("Jimmy Butler III")
    assert normalize_name("Dončić, Luka") == "luka doncic"


def test_official_status_overrides_espn():
    espn = pd.DataFrame(
        {
            "team_id": ["1", "1"],
            "athlete_id": ["a", "b"],
            "name": ["A", "B"],
            "status": ["Day-To-Day", "Out"],
        }
    )
    official = pd.DataFrame(
        {"team_id": ["1"], "athlete_id": ["a"], "name": ["A"], "status": ["Doubtful"]}
    )
    both = combine(espn, official).set_index("athlete_id")
    assert both.loc["a", "status"] == "Doubtful" and both.loc["a", "p_play"] == 0.03
    assert both.loc["b", "p_play"] == 0.0


def test_a_failing_official_report_falls_back_to_espn(monkeypatch):
    espn = pd.DataFrame(
        {"team_id": ["1"], "athlete_id": ["a"], "name": ["A"], "status": ["Out"]}
    )
    monkeypatch.setattr(pipeline, "fetch_injuries", lambda client, ids: espn)

    def blocked(*args, **kwargs):
        raise RuntimeError("403 Forbidden")

    monkeypatch.setattr(pipeline, "official_injuries", blocked)
    injuries, source = pipeline.gather_injuries(
        None, ["g1"], 2027, pd.Timestamp("2026-10-27T20:00Z"), TEAMS, pd.DataFrame()
    )
    assert source == "ESPN"
    assert injuries["p_play"].tolist() == [0.0]


def test_latest_report_is_the_newest_published_by_now(monkeypatch):
    from nbapredicts import injuries

    pdf = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-10-27_{}.pdf"
    names = ["12_15AM", "11_45AM", "05PM", "05_30PM", "06_15PM"]
    asked = []

    class Page:
        text = " ".join(f'<a href="{pdf.format(n)}">' for n in names)

        def raise_for_status(self) -> None:
            pass

    def get(url, headers, timeout):
        asked.append((url, headers))
        return Page()

    monkeypatch.setattr(injuries.requests, "get", get)
    # 6:00 PM EDT: the 6:15 PM report is not out yet.
    evening = injuries.latest_report_url(2027, pd.Timestamp("2026-10-27T22:00Z"))
    assert evening == pdf.format("05_30PM")
    # 12:30 AM EDT: only the 12:15 AM report is.
    night = injuries.latest_report_url(2027, pd.Timestamp("2026-10-27T04:30Z"))
    assert night == pdf.format("12_15AM")
    # 5:10 PM EDT: a name with the hour only is on the hour.
    five = injuries.latest_report_url(2027, pd.Timestamp("2026-10-27T21:10Z"))
    assert five == pdf.format("05PM")
    assert asked[0] == (
        "https://official.nba.com/nba-injury-report-2026-27-season/",
        {"User-Agent": "research-client/1.0"},
    )
