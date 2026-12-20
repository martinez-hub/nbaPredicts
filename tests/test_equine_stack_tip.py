"""Stack-tip resolution (scripts/equine_stack_tip.py) against a fake GitHub API."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "equine_stack_tip.py"
REPO = "mit-ll-responsible-ai/equine"


@pytest.fixture()
def tip(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("equine_stack_tip", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        f'deps = ["equine @ git+https://github.com/{REPO}.git@{"0" * 40}"]\n'
    )
    return mod


def pr(number: int, base: str, head: str) -> dict:
    return {
        "number": number,
        "title": f"PR {number}",
        "base": {"ref": base},
        "head": {"ref": head, "sha": f"{number:040d}", "repo": {"full_name": REPO}},
    }


def stack_and_strays(n_stack: int, n_strays: int) -> list[dict]:
    """A linear stack s1..sN on main, plus single PRs on main that nothing builds on."""
    stack = [
        pr(i, "main" if i == 1 else f"s{i - 1}", f"s{i}") for i in range(1, n_stack + 1)
    ]
    strays = [pr(1000 + i, "main", f"o{i}") for i in range(n_strays)]
    return stack + strays


class FakeGitHub:
    """Serves open PRs in pages like the REST API (newest first), and compares
    that always report a linear stack."""

    def __init__(self, prs: list[dict]):
        self.prs = sorted(prs, key=lambda p: -p["number"])

    def __call__(self, path: str, **params):
        if path.endswith("/pulls"):
            per_page = int(params.get("per_page", 30))
            page = int(params.get("page", 1))
            return self.prs[(page - 1) * per_page : page * per_page]
        if "/compare/" in path:
            return {"behind_by": 0}
        raise AssertionError(path)


def run(mod, monkeypatch, prs, *argv):
    monkeypatch.setattr(mod, "gh", FakeGitHub(prs))
    monkeypatch.setattr("sys.argv", ["equine_stack_tip.py", *argv])
    return mod.main()


def test_tip_is_found_past_the_first_page_of_open_prs(tip, monkeypatch, capsys):
    # 101 open PRs: the newest-first first page holds the strays and the top
    # of the stack but not its bottom, so one page alone resolves a wrong tip.
    prs = stack_and_strays(n_stack=90, n_strays=11)
    assert run(tip, monkeypatch, prs, "--write") == 0
    pinned = json.loads((tip.ROOT / "equine_stack.json").read_text())
    assert pinned["prs"] == list(range(1, 91))
    assert pinned["commit"] == f"{90:040d}"
    assert f"{90:040d}" in (tip.ROOT / "pyproject.toml").read_text()


def test_a_chain_that_drops_an_open_stacked_pr_keeps_the_pin(tip, monkeypatch, capsys):
    prs = stack_and_strays(n_stack=5, n_strays=1)
    (tip.ROOT / "equine_stack.json").write_text(
        json.dumps({"commit": "0" * 40, "prs": [1, 2, 3, 4, 5, 6]})
    )
    # PR 6 is still open but no longer reachable from main.
    prs.append(pr(6, "elsewhere", "s6"))
    before = (tip.ROOT / "pyproject.toml").read_text()
    assert run(tip, monkeypatch, prs, "--write") == 1
    assert "drops open PRs [6]" in capsys.readouterr().out
    assert (tip.ROOT / "pyproject.toml").read_text() == before
    kept = json.loads((tip.ROOT / "equine_stack.json").read_text())
    assert kept["prs"] == [1, 2, 3, 4, 5, 6]


def test_merged_prs_leaving_the_stack_still_move_the_pin(tip, monkeypatch):
    prs = stack_and_strays(n_stack=3, n_strays=0)
    (tip.ROOT / "equine_stack.json").write_text(
        json.dumps({"commit": "0" * 40, "prs": [0, 1, 2, 3]})  # PR 0 merged since
    )
    assert run(tip, monkeypatch, prs, "--write") == 0
    assert json.loads((tip.ROOT / "equine_stack.json").read_text())["prs"] == [1, 2, 3]
