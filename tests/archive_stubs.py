"""Stubs for the archive script tests: no network, and every output goes to
the test's own folder."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path

import requests

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str):
    """A fresh copy of scripts/<name>.py, imported the way it runs: with
    scripts/ on sys.path, so its imports of other scripts resolve."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SCRIPTS))
    return mod


def answer(
    status: int = 200,
    body: bytes = b"{}",
    headers: dict | None = None,
    url: str = "https://example.invalid/x",
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    resp._content = body
    resp._content_consumed = True  # iter_content then serves _content
    resp.url = url
    return resp


class StubSession(requests.Session):
    """Answers each request with route(method, url, params): a Response, or
    an exception to raise."""

    def __init__(self, route: Callable):
        super().__init__()
        self.route = route
        self.calls: list[tuple[str, str, dict | None]] = []

    def request(self, method, url, params=None, **kwargs):
        self.calls.append((method, url, params))
        out = self.route(method, url, params)
        if isinstance(out, BaseException):
            raise out
        return out


def exit_code(fn: Callable[[], object]) -> int | str | None:
    """fn's exit status: 0 when it returns, else its SystemExit code."""
    try:
        fn()
    except SystemExit as stop:
        return stop.code
    return 0
