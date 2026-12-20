"""How each archive script retries a request: the number of requests, the
waits between them, and what a refusal, a 404 or a bad answer does. Stub
sessions, no network; time.sleep records the waits instead of sleeping."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest
import requests

from .archive_stubs import SCRIPTS, StubSession, answer, exit_code, load

URL = "https://example.invalid/x"
DOWN = requests.ConnectionError("connection dropped")
BAD_JSON = b'{"cut off'


class Session(StubSession):
    """Gives the queued answers in order and records each request's other
    arguments (timeout, headers)."""

    def __init__(self, *answers):
        queue = list(answers)
        super().__init__(lambda method, url, params: queue.pop(0))
        self.kwargs: list[dict] = []

    def request(self, method, url, params=None, **kwargs):
        self.kwargs.append(kwargs)
        return super().request(method, url, params=params, **kwargs)


@pytest.fixture()
def waits(monkeypatch):
    seen: list[float] = []
    monkeypatch.setattr(time, "sleep", seen.append)
    return seen


def ra(value: str, status: int = 503):
    return answer(status, headers={"Retry-After": value})


def ok(body: bytes = b'{"ok": 1}'):
    return answer(200, body)


# --------------------------------------------------------------------------
# polymarket_archive.request: 6 tries, a pause before each; 401/403/451 are
# refusals; 429 and 5xx wait (Retry-After, else 10 s x try) and retry;
# other errors raise at once.
# --------------------------------------------------------------------------


@pytest.fixture()
def pa():
    return load("polymarket_archive")


@pytest.mark.parametrize("failure", [answer(503), DOWN], ids=["503", "no answer"])
def test_polymarket_gives_up_after_6_tries(pa, waits, failure):
    s = Session(*[failure] * 6)
    with pytest.raises(RuntimeError) as err:
        pa.request(s, "GET", URL, params={"a": 1})
    assert not isinstance(err.value, pa.Refused)
    assert isinstance(err.value, pa.ITEM_ERRORS)
    assert len(s.calls) == 6
    assert s.calls[0] == ("GET", URL, {"a": 1})
    assert [k["timeout"] for k in s.kwargs] == [60] * 6
    assert waits == [0.25, 10, 0.25, 20, 0.25, 30, 0.25, 40, 0.25, 50, 0.25, 60]


def test_polymarket_waits_out_retry_after(pa, waits):
    s = Session(ra("7", 429), ok())
    assert pa.request(s, "GET", URL, pause=0.1) == {"ok": 1}
    assert len(s.calls) == 2
    assert waits == [0.1, 7.0, 0.1]


@pytest.mark.parametrize("status", [401, 403, 451])
def test_polymarket_refusal_raises_after_one_request(pa, waits, status):
    s = Session(answer(status), ok())
    with pytest.raises(pa.Refused, match=f"{status} from {URL}"):
        pa.request(s, "GET", URL)
    assert len(s.calls) == 1
    assert waits == [0.25]


def test_polymarket_404_raises_at_once(pa, waits):
    s = Session(answer(404), ok())
    with pytest.raises(requests.HTTPError):
        pa.request(s, "GET", URL)
    assert len(s.calls) == 1


def test_polymarket_bad_json_raises_at_once(pa, waits):
    s = Session(ok(BAD_JSON), ok())
    with pytest.raises(ValueError):
        pa.request(s, "GET", URL)
    assert len(s.calls) == 1


def test_polymarket_other_status_is_read_as_an_answer(pa, waits):
    s = Session(answer(618, b'{"a": 1}'))
    assert pa.request(s, "GET", URL) == {"a": 1}


# --------------------------------------------------------------------------
# history_archive.wikidata_rows: 4 tries, no pause; 401/403 exit 2; 429 and
# 5xx wait (Retry-After, else 30 s x try); a 200 that is not JSON is cut
# off and retried; None after the last try.
# --------------------------------------------------------------------------

BINDINGS = b'{"results": {"bindings": [{"x": {"value": "1"}}]}}'


@pytest.fixture()
def ha():
    return load("history_archive")


@pytest.mark.parametrize(
    "failure",
    [answer(503), DOWN, ok(BAD_JSON)],
    ids=["503", "no answer", "cut off"],
)
def test_wikidata_gives_up_after_4_tries(ha, waits, failure):
    s = Session(*[failure] * 4)
    assert ha.wikidata_rows(s, "SELECT 1") is None
    assert len(s.calls) == 4
    assert s.calls[0] == ("GET", ha.SPARQL, {"query": "SELECT 1"})
    assert [k["timeout"] for k in s.kwargs] == [120] * 4
    assert s.kwargs[0]["headers"] == {
        "Accept": "application/sparql-results+json",
        "User-Agent": ha.WIKIMEDIA_USER_AGENT,
    }
    assert waits == [30, 60, 90, 120]


def test_wikidata_waits_out_retry_after(ha, waits):
    s = Session(ra("7", 429), ok(BAD_JSON), ok(BINDINGS))
    assert ha.wikidata_rows(s, "q") == [{"x": "1"}]
    assert waits == [7.0, 60]


@pytest.mark.parametrize("status", [401, 403])
def test_wikidata_refusal_exits_2_after_one_request(ha, waits, status):
    s = Session(answer(status), ok(BINDINGS))
    assert exit_code(lambda: ha.wikidata_rows(s, "q")) == 2
    assert len(s.calls) == 1


@pytest.mark.parametrize("status", [404, 451])
def test_wikidata_other_errors_raise_at_once(ha, waits, status):
    s = Session(answer(status), ok(BINDINGS))
    with pytest.raises(requests.HTTPError):
        ha.wikidata_rows(s, "q")
    assert len(s.calls) == 1
    assert waits == []


def test_wikidata_json_without_results_raises(ha, waits):
    s = Session(ok(b"{}"), ok(BINDINGS))
    with pytest.raises(KeyError):
        ha.wikidata_rows(s, "q")
    assert len(s.calls) == 1


# --------------------------------------------------------------------------
# bluesky_history.get_page: 5 tries, 0.5 s before each; 401/403 exit 2; any
# other status but 200 waits (Retry-After, else 10 s x try) and retries.
# --------------------------------------------------------------------------


@pytest.fixture()
def bh():
    return load("bluesky_history")


@pytest.mark.parametrize(
    "failure", [answer(503), answer(404), DOWN], ids=["503", "404", "no answer"]
)
def test_bluesky_gives_up_after_5_tries(bh, waits, failure):
    s = Session(*[failure] * 5)
    with pytest.raises(RuntimeError):
        bh.get_page(s, "someone.bsky.social", "c1")
    assert len(s.calls) == 5
    assert s.calls[0] == (
        "GET",
        bh.BLUESKY,
        {
            "actor": "someone.bsky.social",
            "limit": 100,
            "filter": "posts_no_replies",
            "cursor": "c1",
        },
    )
    assert [k["timeout"] for k in s.kwargs] == [60] * 5
    assert waits == [0.5, 10, 0.5, 20, 0.5, 30, 0.5, 40, 0.5, 50]


def test_bluesky_waits_out_retry_after(bh, waits):
    s = Session(ra("7", 429), ok(b'{"feed": []}'))
    assert bh.get_page(s, "someone.bsky.social", None) == {"feed": []}
    assert s.calls[0][2] == {
        "actor": "someone.bsky.social",
        "limit": 100,
        "filter": "posts_no_replies",
    }
    assert waits == [0.5, 7.0, 0.5]


@pytest.mark.parametrize("status", [401, 403])
def test_bluesky_refusal_exits_2_after_one_request(bh, waits, status):
    s = Session(answer(status), ok())
    assert exit_code(lambda: bh.get_page(s, "someone.bsky.social", None)) == 2
    assert len(s.calls) == 1


def test_bluesky_bad_json_raises_at_once(bh, waits):
    s = Session(ok(BAD_JSON), ok())
    with pytest.raises(ValueError):
        bh.get_page(s, "someone.bsky.social", None)
    assert len(s.calls) == 1


# --------------------------------------------------------------------------
# wikipedia_archive.fetch: 6 tries, 0.5 s before each; 404 is None; 401/403
# exit 2; any other status but 200 waits Retry-After + 1 s (else 10 s x
# try) and retries; no answer waits 30 s x try; GaveUp after the last try.
# --------------------------------------------------------------------------


@pytest.fixture()
def wk(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))  # as when run from scripts/
    return load("wikipedia_archive")


def test_wikipedia_gives_up_after_6_tries(wk, waits):
    s = Session(*[answer(503)] * 6)
    with pytest.raises(wk.GaveUp):
        wk.fetch(s, URL)
    assert len(s.calls) == 6
    assert [k["timeout"] for k in s.kwargs] == [60] * 6
    assert waits == [0.5, 10, 0.5, 20, 0.5, 30, 0.5, 40, 0.5, 50, 0.5, 60]


def test_wikipedia_no_answer_waits_30_s_a_try(wk, waits):
    s = Session(*[DOWN] * 6)
    with pytest.raises(wk.GaveUp):
        wk.fetch(s, URL)
    assert waits == [0.5, 30, 0.5, 60, 0.5, 90, 0.5, 120, 0.5, 150, 0.5, 180]


def test_wikipedia_404_is_none_after_one_request(wk, waits):
    s = Session(answer(404), ok())
    assert wk.fetch(s, URL) is None
    assert len(s.calls) == 1
    assert waits == [0.5]


@pytest.mark.parametrize("status", [401, 403])
def test_wikipedia_refusal_exits_2_after_one_request(wk, waits, status):
    s = Session(answer(status), ok())
    assert exit_code(lambda: wk.fetch(s, URL)) == 2
    assert len(s.calls) == 1


@pytest.mark.parametrize(
    "first, wait",
    [
        (ra("5", 429), 6.0),
        (ra("0", 429), 1.0),
        (ra("soon"), 10.0),
        (answer(400), 10.0),
        (answer(302), 10.0),
    ],
    ids=["seconds", "zero", "unreadable", "400", "302"],
)
def test_wikipedia_waits_retry_after_plus_one(wk, waits, first, wait):
    s = Session(first, ok())
    assert wk.fetch(s, URL) == {"ok": 1}
    assert waits == [0.5, wait, 0.5]


@pytest.mark.parametrize("value", ["nan", "-5", "inf"])
def test_wikipedia_unusable_retry_after_waits_the_default(wk, waits, value):
    # time.sleep raises on nan, a negative wait and inf.
    s = Session(ra(value), ok())
    assert wk.fetch(s, URL) == {"ok": 1}
    assert waits == [0.5, 10.0, 0.5]


def test_wikipedia_waits_are_capped(wk, waits):
    s = Session(ra("86400"), ok())
    wk.fetch(s, URL)
    assert waits == [0.5, 600.0, 0.5]


def test_wikipedia_reads_an_http_date_retry_after(wk, waits):
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=120), usegmt=True)
    s = Session(ra(when), ok())
    wk.fetch(s, URL)
    assert 100 < waits[1] <= 121


def test_wikipedia_bad_json_raises_at_once(wk, waits):
    s = Session(ok(BAD_JSON), ok())
    with pytest.raises(ValueError):
        wk.fetch(s, URL)
    assert len(s.calls) == 1


def test_wikipedia_stops_after_5_give_ups_in_a_row(wk, waits, tmp_path, monkeypatch):
    players = [
        {
            "p": f"http://www.wikidata.org/entity/Q{i}",
            "article": f"https://en.wikipedia.org/wiki/Player_{i}",
        }
        for i in range(8)
    ]
    (tmp_path / "players.json").write_text(json.dumps(players))
    monkeypatch.setattr(wk, "PLAYERS", tmp_path / "players.json")
    monkeypatch.setattr(wk, "OUT", tmp_path / "wikipedia")
    s = StubSession(lambda *a: answer(503))
    monkeypatch.setattr(wk.requests, "Session", lambda: s)
    assert exit_code(wk.main) == 1
    assert len(s.calls) == 5 * 6  # five players, six tries each
