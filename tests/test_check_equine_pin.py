"""The equine-stack push job's guard (scripts/check_equine_pin.py)."""

from __future__ import annotations

import importlib.util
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
# A uv.lock cut down to the shapes that matter: a git, an editable and a
# registry package with files.
LOCK = """version = 1
revision = 5
requires-python = "==3.12.*"

[[package]]
name = "equine"
version = "0.1.9.dev1+g{sha7}"
source = {{ git = "{url}?rev={sha}#{sha}" }}
dependencies = [
    {{ name = "requests" }},
]

[[package]]
name = "nbapredicts"
version = "0.1.0"
source = {{ editable = "." }}
dependencies = [
    {{ name = "equine" }},
    {{ name = "requests" }},
]

[package.metadata]
requires-dist = [
    {{ name = "equine", git = "{url}?rev={sha}" }},
    {{ name = "requests", specifier = ">=2.32" }},
]

[[package]]
name = "requests"
version = "{version}"
source = {{ registry = "{registry}" }}
sdist = {{ url = "https://files.example/r-{version}.tar.gz", hash = "sha256:{h}" }}
wheels = [
    {{ url = "{wheel}", hash = "sha256:{h}" }},
]
{extra}"""
EXTRA = """
[[package]]
name = "extra"
version = "1.0"
source = { registry = "https://pypi.org/simple" }
"""

FILES = 'wheels = [{ url = "https://e.example/x.whl", hash = "sha256:00" }]\n'


def pyproject(url: str = URL, sha: str = NEW) -> str:
    return PYPROJECT.format(url=url, sha=sha)


def lock(
    sha: str = NEW,
    url: str = URL,
    version: str = "2.32.3",
    registry: str = "https://pypi.org/simple",
    wheel: str = "https://files.example/requests-py3-none-any.whl",
    extra: str = "",
) -> str:
    return LOCK.format(
        sha=sha,
        sha7=sha[:7],
        url=url,
        version=version,
        registry=registry,
        wheel=wheel,
        h="0" * 64,
        extra=extra,
    )


def stack(commit: str = NEW) -> str:
    return json.dumps({"repo": "mit-ll-responsible-ai/equine", "commit": commit})


def folders(tmp_path, *, new_pyproject=None, new_lock=None, stack_json=None):
    """The base commit's pin files at OLD and the new ones (by default, the
    same files moved to NEW)."""
    base, new = tmp_path / "base", tmp_path / "new"
    base.mkdir()
    new.mkdir()
    (base / "pyproject.toml").write_text(pyproject(sha=OLD))
    (base / "uv.lock").write_text(lock(sha=OLD))
    (new / "pyproject.toml").write_text(new_pyproject or pyproject())
    (new / "uv.lock").write_text(new_lock or lock())
    (new / "equine_stack.json").write_text(stack_json or stack())
    return base, new


def check(tmp_path, **files):
    base, new = folders(tmp_path, **files)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), str(base), str(new)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return out.returncode, out.stdout


def test_only_the_pin_moved(tmp_path):
    code, out = check(tmp_path)
    assert code == 0, out
    assert "::" not in out


def test_a_dropped_dependency_passes(tmp_path):
    dropped = lock().split('\n[[package]]\nname = "requests"')[0]
    code, out = check(tmp_path, new_lock=dropped)
    assert code == 0, out


@pytest.mark.parametrize(
    "new",
    [
        # pyproject.toml: another line changed or was added; the pin points
        # somewhere else or is not a full SHA.
        {"new_pyproject": pyproject().replace("2.32", "2.0")},
        {"new_pyproject": pyproject() + '"evil @ git+https://e.example/x"\n'},
        {"new_pyproject": pyproject(url="https://e.example/equine.git")},
        {"new_pyproject": pyproject(sha="main")},
        # equine_stack.json does not parse, has no full SHA, or disagrees.
        {"stack_json": "{not json"},
        {"stack_json": json.dumps(["commit"])},
        {"stack_json": stack(commit=NEW[:7])},
        {"stack_json": stack(commit="c" * 40)},
        # uv.lock: a package added, or one with another version, source or
        # file; EQUINE at another SHA or from elsewhere; not TOML.
        {"new_lock": lock(extra=EXTRA)},
        {"new_lock": lock(version="2.32.4")},
        {"new_lock": lock(registry="https://e.example/simple")},
        {"new_lock": lock(wheel="https://e.example/requests-py3-none-any.whl")},
        {"new_lock": lock(sha="c" * 40)},
        {"new_lock": lock(url="https://e.example/equine.git")},
        {"new_lock": "not = [toml"},
        {"new_lock": lock().replace("source = { git", FILES + "source = { git")},
        {"new_lock": lock().replace('source = { git = "', 'source = "git+')},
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
        "lock-package-added",
        "lock-version-changed",
        "lock-source-changed",
        "lock-file-changed",
        "lock-equine-other-sha",
        "lock-equine-elsewhere",
        "lock-not-toml",
        "lock-equine-with-files",
        "lock-odd-shape",
    ],
)
def test_anything_else_fails(tmp_path, new):
    code, out = check(tmp_path, **new)
    assert code == 1
    assert out.startswith("::error::")


def test_without_tomllib_the_lock_is_skipped(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("check_equine_pin", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "tomllib", None)
    base, new = folders(tmp_path, new_lock=lock(extra=EXTRA))
    assert mod.main([str(base), str(new)]) == 0
    assert capsys.readouterr().out.startswith("::warning::")
