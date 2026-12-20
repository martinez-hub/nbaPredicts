"""Check the pin files the equine-stack workflow's push job is about to commit.

They come from the job that builds and tests EQUINE from unmerged upstream
branches, so they are checked before they reach main:

- pyproject.toml may differ from the base commit's only in the SHA of the
  EQUINE git pin;
- equine_stack.json must parse and name that same commit;
- in uv.lock, EQUINE must come from the same git repository at that commit,
  and every other package must appear in the base commit's uv.lock with the
  same name, version, source and files (URL and hash). A new or changed
  dependency fails the check; a dropped one passes.

    python3 scripts/check_equine_pin.py BASE_DIR NEW_DIR

BASE_DIR holds the base commit's pyproject.toml and uv.lock; NEW_DIR holds
the new pyproject.toml, uv.lock and equine_stack.json. Prints a GitHub
``::error::`` line and exits 1 when a check fails. Standard library only: the
push job runs it with the runner's python3, without uv. uv.lock is TOML and
tomllib needs Python 3.11; without it the lock check is skipped with a
``::warning::`` line.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

PIN = re.compile(r"(equine\.git@)([0-9a-f]{40})")
SHA = re.compile(r"[0-9a-f]{40}")


def problem(head: str, new: str, stack_json: str) -> str | None:
    """What is wrong with the new pyproject.toml and equine_stack.json, or None."""
    if PIN.sub(r"\1<sha>", head) != PIN.sub(r"\1<sha>", new):
        return "pyproject.toml changes more than the EQUINE pin's SHA"
    pins = PIN.findall(new)
    if len(pins) != 1:
        return f"pyproject.toml has {len(pins)} EQUINE pins, expected 1"
    try:
        stack = json.loads(stack_json)
    except ValueError as e:
        return f"equine_stack.json does not parse: {e}"
    commit = stack.get("commit") if isinstance(stack, dict) else None
    if not isinstance(commit, str) or not SHA.fullmatch(commit):
        return "equine_stack.json has no 40-character commit SHA"
    if commit != pins[0][1]:
        return "equine_stack.json and pyproject.toml pin different commits"
    return None


def _table(pkg: object) -> bool:
    return isinstance(pkg, dict)


def _key(pkg: dict) -> tuple[str, str, str]:
    source = json.dumps(pkg.get("source"), sort_keys=True)
    return str(pkg.get("name")), str(pkg.get("version")), source


def _files(pkg: dict) -> list[tuple[str, str]]:
    entries = [pkg["sdist"]] if isinstance(pkg.get("sdist"), dict) else []
    entries += [w for w in pkg.get("wheels", []) if isinstance(w, dict)]
    return sorted(
        (str(e.get("url") or e.get("path") or ""), str(e.get("hash") or ""))
        for e in entries
    )


def lock_problem(head_lock: str, new_lock: str, sha: str) -> str | None:
    """What is wrong with the new uv.lock for an EQUINE pin at ``sha``, or None."""
    try:
        head = [p for p in tomllib.loads(head_lock).get("package", []) if _table(p)]
        new = [p for p in tomllib.loads(new_lock).get("package", []) if _table(p)]
    except ValueError as e:
        return f"uv.lock does not parse: {e}"
    head_equine = [p for p in head if p.get("name") == "equine"]
    new_equine = [p for p in new if p.get("name") == "equine"]
    if len(head_equine) != 1 or len(new_equine) != 1:
        return "uv.lock must hold exactly one equine package"
    repo = str((head_equine[0].get("source") or {}).get("git", "")).split("?")[0]
    if (new_equine[0].get("source") or {}).get("git") != f"{repo}?rev={sha}#{sha}":
        return f"uv.lock does not take equine from {repo} at {sha}"
    if _files(new_equine[0]):
        return "uv.lock lists files for equine, which is built from git"
    known = {_key(p): _files(p) for p in head if p.get("name") != "equine"}
    for p in new:
        if p.get("name") == "equine":
            continue
        name, version, _ = key = _key(p)
        if key not in known:
            return f"uv.lock adds or changes {name} {version}"
        if _files(p) != known[key]:
            return f"uv.lock changes the files of {name} {version}"
    return None


def main(argv: list[str]) -> int:
    try:
        base, new = (Path(p) for p in argv)
        head_pyproject = (base / "pyproject.toml").read_text()
        head_lock = (base / "uv.lock").read_text()
        new_pyproject = (new / "pyproject.toml").read_text()
        new_lock = (new / "uv.lock").read_text()
        stack_json = (new / "equine_stack.json").read_text()
    except (OSError, ValueError) as e:
        print(f"::error::cannot read the pin files: {e}")
        return 1
    if msg := problem(head_pyproject, new_pyproject, stack_json):
        print(f"::error::{msg}")
        return 1
    if tomllib is None:
        print("::warning::uv.lock not checked: tomllib needs Python 3.11 or later")
        return 0
    try:
        msg = lock_problem(head_lock, new_lock, json.loads(stack_json)["commit"])
    except (AttributeError, TypeError) as e:
        msg = f"uv.lock has an unexpected shape: {e}"
    if msg:
        print(f"::error::{msg}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
