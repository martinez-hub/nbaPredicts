"""Openly licensed NBA datasets from Hugging Face and GitHub, kept local.

    uv run python scripts/open_data_archive.py

Run again (the weekly refresh does), a Hugging Face dataset is downloaded
again only when its revision changed, and each repository moves to its
remote's latest commit. A source that fails (an error answer, a licence that
changed, a git command that fails) does not stop the others; the run then
names it and exits 1, so the weekly refresh tries again the next morning.

Hugging Face datasets (licence checked on each card, files from /resolve):
- minmaxxxer: closing lines and results 2024-25, 2025-26 and 2026-27 odds
  (CC BY 4.0)
- cbratkovics/nba-game-logs: player game logs 2021-22 to 2025-26 (CC0)

GitHub repositories (shallow clones):
- shufinskiy/nba_data: shot detail and play-by-play from 1996-97, pbpstats
  possessions 2000-01 to 2024-25, the NBA's live play-by-play with x/y from
  2020-21, matchups (Apache-2.0 repository over NBA data)
- nsandholtz/nba_replay: one 2012-13 game of STATS tracking, released with
  STATS's consent (MIT code)
- dcervone/EPVDemo: one game of STATS tracking from the expected-possession-
  value paper (no licence file; local research only)

Not archived: a Polymarket order-book capture (its licence states no terms)
and a 22.6 GB Hugging Face archive that repeats shufinskiy's files.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_local" / "open"
USER_AGENT = "research-client/1.0"
HF_DATASETS = {
    "minmaxxxer/nba-closing-lines-ats-2024-25": "cc-by-4.0",
    "minmaxxxer/nba-closing-lines-ats-2025-26": "cc-by-4.0",
    "minmaxxxer/nba-odds-2026-27": "cc-by-4.0",
    "cbratkovics/nba-game-logs": "cc0-1.0",
}
REPOS = ("shufinskiy/nba_data", "nsandholtz/nba_replay", "dcervone/EPVDemo")

log = logging.getLogger("open_data_archive")


def read_stamp(path: Path) -> str | None:
    """The saved revision, or None when there is none or it cannot be read
    (a cut-off write), so the dataset is downloaded again."""
    try:
        return path.read_text().strip() if path.exists() else None
    except (OSError, ValueError) as err:
        log.warning("%s: unreadable (%s); downloading again", path, err)
        return None


def hf_dataset(s: requests.Session, name: str, licence: str) -> bool:
    """Bring the local copy to the dataset's current revision; False when it
    could not be (the licence changed)."""
    resp = s.get(f"https://huggingface.co/api/datasets/{name}", timeout=60)
    resp.raise_for_status()
    info = resp.json()
    card = (info.get("cardData") or {}).get("license")
    if card != licence:
        log.warning("%s: licence is now %r, not %r: skipped", name, card, licence)
        return False
    files = [x["rfilename"] for x in info.get("siblings", [])]
    folder = OUT / "huggingface" / name.replace("/", "__")
    revision = info["sha"]
    stamp = folder / ".revision"
    if read_stamp(stamp) == revision:
        log.info("%s: unchanged", name)
        return True
    for f in files:
        if f == ".gitattributes":
            continue
        dest = folder / f
        resp = s.get(
            f"https://huggingface.co/datasets/{name}/resolve/{revision}/{f}",
            timeout=300,
        )
        resp.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(resp.content)
        tmp.rename(dest)
        time.sleep(0.2)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(stamp, revision)
    log.info("%s: %d files at revision %s", name, len(files), revision[:8])
    return True


def git(name: str, where: Path, verb: str, *args: str) -> bool:
    cmd = ["git", "-C", str(where), verb, *args]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        log.warning("%s: git %s failed: %s", name, verb, done.stderr.strip())
    return done.returncode == 0


def repo(name: str) -> bool:
    """Clone the repository, or move the clone to the remote's latest commit.

    The clones are shallow (depth 1), and a shallow clone cannot always
    fast-forward (after the remote rewrites its history, a pull fails every
    time), so the latest commit is fetched and checked out with a hard reset."""
    dest = OUT / "github" / name.replace("/", "__")
    if dest.exists():
        if not (
            git(name, dest, "fetch", "-q", "--depth", "1", "origin", "HEAD")
            and git(name, dest, "reset", "-q", "--hard", "FETCH_HEAD")
        ):
            return False
        log.info("%s: up to date", name)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{name}.git"
    if not git(name, dest.parent, "clone", "-q", "--depth", "1", url, str(dest)):
        return False
    log.info("%s: cloned", name)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    failed = []
    for name, licence in HF_DATASETS.items():
        try:
            ok = hf_dataset(s, name, licence)
        except (requests.RequestException, ValueError, KeyError, OSError) as err:
            log.warning("%s: %s", name, err)
            ok = False
        if not ok:
            failed.append(name)
    for name in REPOS:
        try:
            ok = repo(name)
        except OSError as err:
            log.warning("%s: %s", name, err)
            ok = False
        if not ok:
            failed.append(name)
    if failed:
        log.error("not refreshed: %s", ", ".join(failed))
        sys.exit(1)
    log.info("all %d sources current", len(HF_DATASETS) + len(REPOS))


if __name__ == "__main__":
    main()
