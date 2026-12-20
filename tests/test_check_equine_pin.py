"""The equine-stack push job's guard (scripts/check_equine_pin.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_equine_pin.py"
URL = "https://github.com/mit-ll-responsible-ai/equine.git"
OLD, NEW = "a" * 40, "b" * 40
PYPROJECT = """[project]
name = "nbapredicts"
dependencies = [
    # Pinned by SHA.
    "equine @ git+{url}@{sha}",
    "requests>=2.32",
]
"""


def stack(commit: str = NEW) -> str:
    return json.dumps({"repo": "mit-ll-responsible-ai/equine", "commit": commit})


def check(tmp_path: Path, new_pyproject: str, stack_json: str) -> tuple[int, str]:
    head = tmp_path / "head.toml"
    head.write_text(PYPROJECT.format(url=URL, sha=OLD))
    new = tmp_path / "pyproject.toml"
    new.write_text(new_pyproject)
    pin = tmp_path / "equine_stack.json"
    pin.write_text(stack_json)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), str(head), str(new), str(pin)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return out.returncode, out.stdout


def test_only_the_sha_moved(tmp_path):
    code, out = check(tmp_path, PYPROJECT.format(url=URL, sha=NEW), stack())
    assert code == 0, out
    assert "::error::" not in out


@pytest.mark.parametrize(
    ("new_pyproject", "stack_json"),
    [
        # Another line changed or was added.
        (PYPROJECT.format(url=URL, sha=NEW).replace("2.32", "2.0"), stack()),
        (
            PYPROJECT.format(url=URL, sha=NEW) + '"evil @ git+https://e.example/x"\n',
            stack(),
        ),
        # The pin points somewhere else, or is not a full SHA.
        (PYPROJECT.format(url="https://e.example/equine.git", sha=NEW), stack()),
        (PYPROJECT.format(url=URL, sha="main"), stack()),
        # equine_stack.json does not parse, has no full SHA, or disagrees.
        (PYPROJECT.format(url=URL, sha=NEW), "{not json"),
        (PYPROJECT.format(url=URL, sha=NEW), json.dumps(["commit"])),
        (PYPROJECT.format(url=URL, sha=NEW), stack(commit="b" * 7)),
        (PYPROJECT.format(url=URL, sha=NEW), stack(commit="c" * 40)),
    ],
    ids=[
        "other-line-changed",
        "line-added",
        "pin-url-changed",
        "pin-not-a-sha",
        "stack-not-json",
        "stack-not-an-object",
        "stack-short-sha",
        "stack-other-sha",
    ],
)
def test_anything_else_fails(tmp_path, new_pyproject, stack_json):
    code, out = check(tmp_path, new_pyproject, stack_json)
    assert code == 1
    assert out.startswith("::error::")
