"""Check the pin files the equine-stack workflow's push job is about to commit.

They come from the job that builds and tests EQUINE from unmerged upstream
branches, so they are checked before they reach main: pyproject.toml may
differ from HEAD's only in the SHA of the EQUINE git pin, and
equine_stack.json must parse and name that same commit. uv.lock is not
checked.

    python3 scripts/check_equine_pin.py HEAD_PYPROJECT NEW_PYPROJECT EQUINE_STACK_JSON

Prints a GitHub ``::error::`` line and exits 1 when a check fails. Standard
library only: the push job runs it with the runner's python3, without uv.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PIN = re.compile(r"(equine\.git@)([0-9a-f]{40})")
SHA = re.compile(r"[0-9a-f]{40}")


def problem(head: str, new: str, stack_json: str) -> str | None:
    """What is wrong with the new files, or None when they pass."""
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


def main(argv: list[str]) -> int:
    try:
        head, new, stack_json = (Path(p).read_text() for p in argv)
    except (OSError, ValueError) as e:
        print(f"::error::cannot read the pin files: {e}")
        return 1
    if msg := problem(head, new, stack_json):
        print(f"::error::{msg}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
