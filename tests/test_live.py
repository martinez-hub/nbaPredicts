from __future__ import annotations

import csv
import gzip

import pandas as pd
import pytest

from nbapredicts import live

NOW = pd.Timestamp("2026-11-14T20:00:00Z")


def test_a_task_runs_once_per_cadence():
    state: dict = {}
    assert live.due(state, "rss", NOW, 2)
    live.mark(state, "rss", NOW)
    assert not live.due(state, "rss", NOW + pd.Timedelta(minutes=1), 2)
    # launchd's 2-minute interval drifts a little: a few seconds early counts.
    assert live.due(state, "rss", NOW + pd.Timedelta(seconds=110), 2)


RSS = """<?xml version="1.0"?><rss><channel>
<item><title><![CDATA[Star ruled out]]></title><link>https://x.test/a</link>
<guid>a1</guid><pubDate>Sat, 14 Nov 2026 19:50:09 GMT</pubDate></item>
<item><title>Guard upgraded</title><link>https://x.test/b</link>
<pubDate>Sat, 14 Nov 2026 19:58:00 GMT</pubDate></item>
</channel></rss>"""


def test_rss_items_read_title_link_and_time():
    items = live.rss_items(RSS)
    assert [i["title"] for i in items] == ["Star ruled out", "Guard upgraded"]
    assert items[0]["key"] == "a1"
    assert items[1]["key"] == "https://x.test/b"  # no guid: the link is the key
    assert items[0]["published"] == "Sat, 14 Nov 2026 19:50:09 GMT"


def test_bluesky_posts_keep_time_text_and_reposts():
    feed = {
        "feed": [
            {
                "post": {
                    "uri": "at://p1",
                    "indexedAt": "2026-11-14T19:50:10Z",
                    "record": {"text": "Scoop", "createdAt": "2026-11-14T19:50:09Z"},
                }
            },
            {
                "post": {
                    "uri": "at://p2",
                    "indexedAt": "2026-11-14T19:00:00Z",
                    "record": {"text": "Old", "createdAt": "2026-11-14T18:59:59Z"},
                },
                "reason": {"$type": "app.bsky.feed.defs#reasonRepost"},
            },
        ]
    }
    posts = live.bluesky_posts(feed, "shamsbot.bsky.social")
    assert [p["key"] for p in posts] == ["at://p1", "at://p2"]
    assert posts[0]["created_at"] == "2026-11-14T19:50:09Z"
    assert posts[0]["text"] == "Scoop" and posts[1]["repost"] is True


def test_append_new_records_first_seen_once(tmp_path):
    path = tmp_path / "rss" / "2026-11.csv"
    rows = [{"key": "a", "title": "A"}, {"key": "b", "title": "B"}]
    assert live.append_new(path, rows, "2026-11-14T20:00:00Z") == 2
    later = [{"key": "b", "title": "B"}, {"key": "c", "title": "C"}]
    assert live.append_new(path, later, "2026-11-14T20:02:00Z") == 1
    with open(path, newline="") as f:
        got = {r["key"]: r["first_seen"] for r in csv.DictReader(f)}
    assert got == {
        "a": "2026-11-14T20:00:00Z",
        "b": "2026-11-14T20:00:00Z",
        "c": "2026-11-14T20:02:00Z",
    }


def test_snapshots_are_kept_only_when_they_change(tmp_path):
    state: dict = {}
    folder = tmp_path / "lineups" / "2026-11-14"
    assert live.save_if_changed(folder, "200000", '{"a": 1}', state, "lineups")
    assert not live.save_if_changed(folder, "200200", '{"a": 1}', state, "lineups")
    assert live.save_if_changed(folder, "200400", '{"a": 2}', state, "lineups")
    files = sorted(p.name for p in folder.iterdir())
    assert files == ["200000.json.gz", "200400.json.gz"]
    with gzip.open(folder / "200400.json.gz", "rt") as f:
        assert f.read() == '{"a": 2}'


def test_book_rows_take_the_best_bid_and_ask():
    books = [
        {
            "asset_id": "t1",
            "timestamp": "1794669728077",
            "bids": [{"price": "0.82", "size": "5"}, {"price": "0.83", "size": "7"}],
            "asks": [{"price": "0.85", "size": "9"}, {"price": "0.84", "size": "3"}],
            "last_trade_price": "0.84",
        }
    ]
    meta = {"t1": ("nba-den-nop-2026-11-14", "m1", "Nuggets")}
    (row,) = live.book_rows(books, meta, "2026-11-14T20:00:00Z")
    assert (row["best_bid"], row["bid_size"]) == (0.83, 7.0)
    assert (row["best_ask"], row["ask_size"]) == (0.84, 3.0)
    assert row["outcome"] == "Nuggets" and row["last_trade"] == 0.84


def test_sweep_moves_only_finished_days_and_months(tmp_path):
    staging, archive = tmp_path / "staging", tmp_path / "archive"
    for rel in (
        "lineups/2026-11-13/200000.json.gz",
        "lineups/2026-11-14/200000.json.gz",
        "polymarket/2026-11-13.csv",
        "rss/2026-10.csv",
        "rss/2026-11.csv",
        "state.json",
    ):
        (staging / rel).parent.mkdir(parents=True, exist_ok=True)
        (staging / rel).write_text("x")
    moved = live.sweep(staging, archive, pd.Timestamp("2026-11-14").date())
    assert moved == 3
    assert (archive / "lineups/2026-11-13/200000.json.gz").exists()
    assert (archive / "polymarket/2026-11-13.csv").exists()
    assert (archive / "rss/2026-10.csv").exists()
    assert (staging / "lineups/2026-11-14/200000.json.gz").exists()
    assert (staging / "rss/2026-11.csv").exists() and (staging / "state.json").exists()


REFS = """<h2>NBA</h2><table><thead><tr><th>Game</th><th>Crew Chief</th>
<th>Referee</th><th>Umpire</th><th>Alternate</th></tr></thead><tbody>
<tr><td>Boston @ Miami</td><td><a href="#">Scott Foster (#48)</a></td>
<td>Ed Malloy (#14)</td><td>Natalie Sago (#9)</td><td></td></tr>
</tbody></table><h2>G League</h2><table><thead><tr><th>Game</th>
<th>Crew Chief</th><th>Referee</th><th>Umpire</th><th>Alternate</th></tr>
</thead><tbody></tbody></table>"""


def test_referee_crews_are_read_from_the_assignments_page():
    crews = live.referee_crews(REFS)
    assert crews == [
        {
            "table": 0,
            "game": "Boston @ Miami",
            "crew_chief": "Scott Foster (#48)",
            "referee": "Ed Malloy (#14)",
            "umpire": "Natalie Sago (#9)",
            "alternate": "",
        }
    ]
    assert live.referee_crews(REFS.split("<tr><td>Boston")[0]) == []


GB = 1024**3


def test_disk_alert_warns_before_the_logger_stops_then_waits():
    state: dict = {}
    first = live.disk_alert(8 * GB, state, NOW)
    assert first and "8.0 GB" in first and "stops at 5 GB" in first
    assert live.disk_alert(8 * GB, state, NOW + pd.Timedelta(hours=1)) is None
    assert live.disk_alert(8 * GB, state, NOW + pd.Timedelta(hours=13))
    assert live.disk_alert(50 * GB, {}, NOW) is None


def test_disk_alert_repeats_hourly_once_the_logger_has_stopped():
    state: dict = {}
    # An earlier low-space warning does not delay the stop alert.
    assert live.disk_alert(8 * GB, state, NOW)
    first = live.disk_alert(3 * GB, state, NOW + pd.Timedelta(minutes=2))
    assert first and "stopped" in first and "3.0 GB" in first
    assert live.disk_alert(3 * GB, state, NOW + pd.Timedelta(minutes=30)) is None
    assert live.disk_alert(3 * GB, state, NOW + pd.Timedelta(minutes=63))


def test_logger_on_a_full_disk_alerts_once_and_remembers(tmp_path, monkeypatch):
    shown = []
    usage = type("Usage", (), {"free": 3 * GB})
    monkeypatch.setattr(live.shutil, "disk_usage", lambda path: usage)
    monkeypatch.setattr(live, "notify", shown.append)
    assert live.Logger(tmp_path, NOW).run() == {"skipped": "low disk"}
    later = NOW + pd.Timedelta(minutes=2)
    assert live.Logger(tmp_path, later).run() == {"skipped": "low disk"}
    assert len(shown) == 1 and "stopped" in shown[0]


def test_every_client_sends_the_same_plain_user_agent():
    from nbapredicts import archive_io, collect, injuries, injury_history

    assert archive_io.USER_AGENT == "research-client/1.0"
    assert live.USER_AGENT == injury_history.USER_AGENT == archive_io.USER_AGENT
    assert injuries._HEADERS == {"User-Agent": archive_io.USER_AGENT}
    assert live.EASTERN == collect.EASTERN == "America/New_York"


def test_the_injury_modules_do_not_load_the_live_logger():
    import subprocess
    import sys

    code = (
        "import sys, nbapredicts.injuries, nbapredicts.injury_history; "
        "print('nbapredicts.live' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


class _Session:
    """Answers each request with the next status code and records the call."""

    def __init__(self, *codes: int) -> None:
        self.codes = list(codes)
        self.calls: list[tuple] = []

    def _answer(self, *call):
        self.calls.append(call)
        return type("Resp", (), {"status_code": self.codes.pop(0)})()

    def get(self, url, **kwargs):
        return self._answer("get", url, kwargs)

    def post(self, url, **kwargs):
        return self._answer("post", url, kwargs)


def test_get_passes_its_arguments_and_returns_the_answer(tmp_path):
    logger = live.Logger(tmp_path, now=NOW)
    logger.session = _Session(200)
    resp = logger.get("https://a.example/x", params={"q": 1}, allow_redirects=False)
    assert resp.status_code == 200
    assert logger.session.calls == [
        (
            "get",
            "https://a.example/x",
            {"timeout": 30, "params": {"q": 1}, "allow_redirects": False},
        )
    ]
    assert "refused" not in logger.state


@pytest.mark.parametrize("method", ["get", "post"])
def test_a_host_that_refuses_is_logged_and_skipped_from_then_on(
    tmp_path, caplog, method
):
    logger = live.Logger(tmp_path, now=NOW)
    logger.session = _Session(403)
    send = {
        "get": lambda url: logger.get(url),
        "post": lambda url: logger.post(url, [{"token_id": "1"}]),
    }[method]
    with caplog.at_level("ERROR", logger="nbapredicts.live"):
        with pytest.raises(live.Refused):
            send("https://b.example/books")
    assert "b.example refused a plain client (403); skipping it" in caplog.text
    assert logger.state["refused"] == {"b.example": logger.stamp}
    with pytest.raises(live.Refused):
        send("https://b.example/other")
    assert len(logger.session.calls) == 1  # the second call never left
    if method == "post":
        assert logger.session.calls[0][2] == {
            "json": [{"token_id": "1"}],
            "timeout": 30,
        }
