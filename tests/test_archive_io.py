"""Shared archive helpers (scripts/archive_io.py) and the Retry-After handling
of the archivers that use them."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest
import requests

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def aio():
    return load("archive_io")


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
    monkeypatch.setattr(mod.time, "sleep", waits.append)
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
