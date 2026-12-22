"""Shared archive helpers (nbapredicts.archive_io) and the Retry-After
handling of the archivers that use them."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest
import requests

from nbapredicts import archive_io

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def aio():
    return archive_io


def answer(status: int, headers: dict | None = None, body: bytes = b"{}"):
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    resp._content = body
    resp.url = "https://example.invalid/x"
    return resp


def http_date(seconds_from_now: float) -> str:
    when = datetime.now(UTC) + timedelta(seconds=seconds_from_now)
    return format_datetime(when, usegmt=True)


def test_atomic_write_replaces_the_file(aio, tmp_path):
    path = tmp_path / "state.json"
    path.write_text("old")
    aio.atomic_write_text(path, '{"a": 1}')
    assert path.read_text() == '{"a": 1}'
    aio.atomic_write_bytes(path, b"\x00\x01")
    assert path.read_bytes() == b"\x00\x01"
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_atomic_write_keeps_the_old_file_when_the_write_raises(
    aio, tmp_path, monkeypatch
):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}')

    def disk_error(fd):
        raise OSError("disk full")

    monkeypatch.setattr(aio.os, "fsync", disk_error)
    with pytest.raises(OSError, match="disk full"):
        aio.atomic_write_text(path, '{"new": true}' * 1000)
    assert path.read_text() == '{"old": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_write_gzip_makes_the_folder_and_names_the_file(aio, tmp_path):
    path = tmp_path / "new" / "a.json.gz"
    aio.write_gzip(path, "é")
    data = path.read_bytes()
    assert gzip.decompress(data) == "é".encode()
    assert data[3] & 0x08 and data[10:17] == b"a.json\0"  # FNAME in the header
    assert [p.name for p in path.parent.iterdir()] == ["a.json.gz"]


def test_write_json_gz_and_write_csv_gz(aio, tmp_path):
    aio.write_json_gz(tmp_path / "a.json.gz", {"a": [1, 2]}, separators=(",", ":"))
    assert gzip.decompress((tmp_path / "a.json.gz").read_bytes()) == b'{"a":[1,2]}'
    rows = [{"x": 1}, {"x": "a,b", "y": 2}]
    aio.write_csv_gz(tmp_path / "b.csv.gz", ["x", "y"], rows)
    data = gzip.decompress((tmp_path / "b.csv.gz").read_bytes())
    assert data == b'x,y\r\n1,\r\n"a,b",2\r\n'


def test_retry_after_seconds(aio):
    assert aio.retry_after(answer(429, {"Retry-After": "120"}), 10) == 120.0


def test_retry_after_http_date(aio):
    wait = aio.retry_after(answer(503, {"Retry-After": http_date(120)}), 10)
    assert 100 < wait <= 120


def test_retry_after_falls_back_to_the_default(aio):
    assert aio.retry_after(answer(429), 30) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "soon"}), 30) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "-5"}), 30) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "nan"}), 30) == 30.0
    # "Now" (0, or a date already past) would spend the tries at once.
    assert aio.retry_after(answer(429, {"Retry-After": http_date(-600)}), 30) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "0"}), 30) == 30.0


def test_retry_after_is_capped(aio):
    cap = aio.MAX_WAIT
    assert cap == 600
    assert aio.retry_after(answer(429, {"Retry-After": "86400"}), 30) == cap
    tomorrow = http_date(86400)
    assert aio.retry_after(answer(503, {"Retry-After": tomorrow}), 30) == cap
    assert aio.retry_after(answer(503), 5000) == cap


class StubSession(requests.Session):
    """Gives the queued answers in order; no network."""

    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)

    def request(self, method, url, *args, **kwargs):
        return self.answers.pop(0)


BINDINGS = b'{"results": {"bindings": [{"x": {"value": "1"}}]}}'


@pytest.mark.parametrize(
    "script, call, body, expected",
    [
        (
            "polymarket_archive",
            lambda m, s: m.request(s, "GET", "https://example.invalid", pause=0),
            b'{"ok": 1}',
            {"ok": 1},
        ),
        (
            "history_archive",
            lambda m, s: m.wikidata_rows(s, "SELECT ?x WHERE {}"),
            BINDINGS,
            [{"x": "1"}],
        ),
        (
            "bluesky_history",
            lambda m, s: m.get_page(s, "someone.bsky.social", None),
            b'{"feed": []}',
            {"feed": []},
        ),
    ],
    ids=["polymarket", "history", "bluesky"],
)
def test_archivers_wait_out_an_http_date_retry_after(
    script, call, body, expected, monkeypatch
):
    mod = load(script)
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    session = StubSession(
        [answer(503, {"Retry-After": http_date(120)}), answer(200, body=body)]
    )
    assert call(mod, session) == expected
    assert any(100 < w <= 120 for w in waits)


@pytest.mark.parametrize(
    "saved, failed, alert",
    [
        (0, 0, False),
        (5, 0, False),
        (0, 1, True),
        (3, 2, False),
        (2, 2, False),
        (2, 3, True),
    ],
)
def test_run_failed(aio, saved, failed, alert):
    assert aio.run_failed(saved, failed) is alert


def test_archive_io_loads_without_third_party_packages():
    # refresh_all imports it before anything else, and must start (and
    # report) even when the environment's packages cannot be loaded.
    code = (
        "import sys, nbapredicts.archive_io; "
        "print(sorted({'numpy', 'pandas', 'requests'} & set(sys.modules)))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


# --------------------------------------------------------------------------
# fetch: one request with retries
# --------------------------------------------------------------------------


class Queue(requests.Session):
    """Gives the queued answers (or raises the queued exceptions) in order
    and records each request."""

    def __init__(self, *answers):
        super().__init__()
        self.answers, self.calls = list(answers), []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        out = self.answers.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


DOWN = requests.ConnectionError("dropped")


@pytest.fixture()
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr(time, "sleep", seen.append)
    return seen


def test_fetch_returns_the_first_usable_answer(waits):
    s = Queue(answer(200, body=b"[1]"))
    resp = archive_io.fetch(s, "u", tries=3, method="POST", timeout=9, params={"a": 1})
    assert resp.json() == [1]
    assert s.calls == [("POST", "u", {"timeout": 9, "params": {"a": 1}})]
    assert waits == []


def test_fetch_returns_other_statuses_to_the_caller(waits):
    s = Queue(answer(404), answer(200))
    assert archive_io.fetch(s, "u", tries=3).status_code == 404
    assert len(s.calls) == 1


@pytest.mark.parametrize("status", [401, 403])
def test_fetch_refusal_raises_without_another_request(waits, status):
    s = Queue(answer(status), answer(200))
    with pytest.raises(archive_io.Refused, match=f"^{status} from "):
        archive_io.fetch(s, "u", tries=3)
    assert len(s.calls) == 1 and waits == []


def test_fetch_refuse_and_retry_are_the_callers(waits):
    s = Queue(answer(403), answer(451))
    assert archive_io.fetch(s, "u", tries=2, refuse=(), retry=()).status_code == 403
    with pytest.raises(archive_io.Refused):
        archive_io.fetch(s, "u", tries=2, refuse=(451,))


def test_fetch_retries_statuses_then_gives_up(waits):
    s = Queue(*[answer(503)] * 3)
    with pytest.raises(archive_io.GaveUp):
        archive_io.fetch(s, "u", tries=3, pause=0.5, wait=7)
    assert len(s.calls) == 3
    assert waits == [0.5, 7, 0.5, 14, 0.5, 21]  # the last try waits too


def test_fetch_retry_status_reads_retry_after_with_pad(waits):
    s = Queue(answer(429, {"Retry-After": "4"}), answer(429), answer(200))
    archive_io.fetch(s, "u", tries=3, wait=5, pad=1)
    assert waits == [5.0, 10]  # 4 + 1, then the default 5 x 2 (no pad)


def test_fetch_no_answer_waits_error_wait(waits):
    s = Queue(DOWN, answer(503), DOWN, answer(200))
    archive_io.fetch(s, "u", tries=4, wait=10, error_wait=30)
    assert waits == [30, 20, 90]
    s = Queue(DOWN, DOWN)
    with pytest.raises(archive_io.GaveUp):
        archive_io.fetch(s, "u", tries=2, wait=10)
    assert waits[3:] == [10, 20]


def test_fetch_all_but_retries_every_other_status(waits):
    s = Queue(answer(404), answer(302), answer(200))
    assert archive_io.fetch(s, "u", tries=3, retry=archive_io.AllBut(200)).ok
    assert len(s.calls) == 3
    assert 404 in archive_io.AllBut(200) and 200 not in archive_io.AllBut(200)


def test_fetch_parse_value_error_is_a_cut_off_answer(waits):
    s = Queue(answer(200, body=b"{"), answer(200, body=b'{"a": 1}'))
    got = archive_io.fetch(
        s, "u", tries=2, wait=10, error_wait=30, parse=lambda r: r.json()
    )
    assert got == {"a": 1}
    assert waits == [30]


def test_fetch_parse_other_errors_raise(waits):
    s = Queue(answer(200, body=b"{}"), answer(200))
    with pytest.raises(KeyError):
        archive_io.fetch(s, "u", tries=2, parse=lambda r: r.json()["x"])
    assert len(s.calls) == 1


def test_fetch_other_exceptions_raise(waits):
    s = Queue(TypeError("bug"), answer(200))
    with pytest.raises(TypeError):
        archive_io.fetch(s, "u", tries=2)


def test_retry_after_pad(aio):
    assert aio.retry_after(answer(429, {"Retry-After": "5"}), 30, pad=1) == 6.0
    assert aio.retry_after(answer(429, {"Retry-After": "0"}), 30, pad=1) == 1.0
    assert aio.retry_after(answer(429), 30, pad=1) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "nan"}), 30, pad=1) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "-5"}), 30, pad=1) == 30.0
    assert aio.retry_after(answer(429, {"Retry-After": "86400"}), 30, pad=1) == 600


def test_streak_stops_at_the_limit_and_ok_starts_again(aio):
    streak = aio.Streak(3)
    assert [streak.failed(), streak.failed()] == [False, False]
    streak.ok()
    assert [streak.failed(), streak.failed(), streak.failed()] == [False, False, True]
    assert streak.count == 3


ARCHIVERS = [
    "history_archive",
    "injury_pdf_archive",
    "kaggle_archive",
    "nba_lineups_archive",
    "open_data_archive",
    "polymarket_archive",
    "sportsdataverse_pin",
    "wikipedia_archive",
]


def test_archive_scripts_do_not_load_the_live_logger():
    # nbapredicts.live brings pandas and the logger's modules; the archive
    # scripts take only the client name, from archive_io.
    code = (
        "import importlib.util, sys\n"
        "for name in sys.argv[2:]:\n"
        "    spec = importlib.util.spec_from_file_location(\n"
        "        name, f'{sys.argv[1]}/{name}.py')\n"
        "    spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "    if 'nbapredicts.live' in sys.modules:\n"
        "        print(name)\n"
        "        break\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS), *ARCHIVERS],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == ""


def test_retry_after_without_a_cap(aio):
    assert (
        aio.retry_after(answer(429, {"Retry-After": "86400"}), 30, max_wait=None)
        == 86400
    )
    assert aio.retry_after(answer(429), 30, max_wait=None) == 30.0


def test_fetch_passes_max_wait_on(waits):
    s = Queue(answer(429, {"Retry-After": "3600"}), answer(200))
    archive_io.fetch(s, "u", tries=2, max_wait=None)
    assert waits == [3600.0]


def test_atomic_write_replaces_a_leftover_temp(aio, tmp_path):
    # A run killed mid-write leaves its temp file; the next write reuses it.
    path = tmp_path / "state.json"
    (tmp_path / ".state.json.tmp").write_text("left by a killed run")
    aio.atomic_write_text(path, "new")
    assert path.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_fetch_parse_json_decode_errors_are_retried(waits):
    s = Queue(answer(200, body=b"{"), answer(200, body=b"{}"))
    assert (
        archive_io.fetch(s, "u", tries=2, parse=lambda r: json.loads(r.content)) == {}
    )
    assert len(s.calls) == 2


def test_fetch_parse_other_value_errors_raise(waits):
    def parse(resp):
        raise ValueError("not a cut-off answer")

    s = Queue(answer(200), answer(200))
    with pytest.raises(ValueError, match="not a cut-off"):
        archive_io.fetch(s, "u", tries=2, parse=parse)
    assert len(s.calls) == 1


def test_wikimedia_user_agent_is_shared():
    expected = (
        "nbaPredicts-research/1.0 (https://github.com/martinez-hub/nbaPredicts) "
        f"python-requests/{requests.__version__}"
    )
    assert archive_io.WIKIMEDIA_USER_AGENT == expected
    assert load("history_archive").WIKIMEDIA_USER_AGENT == expected
    assert load("wikipedia_archive").WIKIMEDIA_USER_AGENT == expected


def test_wikipedia_archive_loads_without_history_archive(tmp_path):
    # Run from another folder, with scripts/ off sys.path.
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('w', sys.argv[1])\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "print('history_archive' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS / "wikipedia_archive.py")],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert done.stdout.strip() == "False"
