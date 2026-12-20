"""Keep local copies of sportsdataverse's NBA data releases (and ESPN's WNBA
ones).

sportsdataverse publishes free parquet files of ESPN and NBA-stats data on
GitHub releases (play-by-play, shots, lineups, possessions, every version of
the official injury report since 2018-12, ...). Upstream can move or drop
release files, so local copies of the files the project relies on are kept
here. They stay in data_local/ (NBA and ESPN data, not ours to republish).

    uv run python scripts/sportsdataverse_pin.py            # every NBA tag
    uv run python scripts/sportsdataverse_pin.py nba_stats_injury_report

A file is downloaded again only when the release's copy changed (size or
update time), and manifest.json records what is on disk. A download that
fails keeps the old copy; the run counts those and exits 1 when some failed
and nothing was fetched, when more failed than were fetched, or when 10 in
a row failed (it stops there).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_io import atomic_write_text, run_failed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_local" / "sportsdataverse"
RELEASES = "https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases"
USER_AGENT = "research-client/1.0"
FAILURES_IN_A_ROW = 10  # downloads that fail in a row stop the run

log = logging.getLogger("sportsdataverse_pin")


def nba_releases(session: requests.Session) -> list[dict]:
    out, page = [], 1
    while True:
        resp = session.get(RELEASES, params={"per_page": 100, "page": page}, timeout=60)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return out
        out += [r for r in rows if wanted(r["tag_name"])]
        page += 1


def wanted(tag: str) -> bool:
    """An NBA release, or one of ESPN's WNBA releases (the WNBA pages are
    built from them). "nba" must be a whole word of the tag: in wnba_* or
    nbagl_* it names another league."""
    return bool(re.search(r"(^|_)nba(_|$)", tag)) or tag.startswith("espn_wnba_")


def _looks_complete(tmp: Path, size: int, name: str) -> bool:
    """The download is the release's file.

    Its size matches, and a parquet starts and ends with PAR1.
    """
    if tmp.stat().st_size != size:
        return False
    if name.endswith(".parquet"):
        with open(tmp, "rb") as f:
            head = f.read(4)
            f.seek(-4, 2)
            return head == b"PAR1" and f.read(4) == b"PAR1"
    return True


def download(session: requests.Session, url: str, tmp: Path) -> str | None:
    """Stream url into tmp; what went wrong when the answer is not the file."""
    with session.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        # e.g. the CDN's "618 jwt:expired" page, outside 4xx/5xx
        if r.status_code != 200:
            return f"HTTP {r.status_code}"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*", help="release tags (default: every NBA tag)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    releases = nba_releases(session)
    if args.tags:
        releases = [r for r in releases if r["tag_name"] in args.tags]
    fetched = failed = in_a_row = 0
    stopped = False
    for rel in releases:
        tag = rel["tag_name"]
        for asset in rel["assets"]:
            name = asset["name"]
            if not name.endswith((".parquet", ".json", ".txt")):
                continue  # the same tables also come as csv and rds
            key = f"{tag}/{name}"
            stamp = {"size": asset["size"], "updated_at": asset["updated_at"]}
            path = OUT / tag / name
            if path.exists() and manifest.get(key) == stamp:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            try:
                problem = download(session, asset["browser_download_url"], tmp)
            except requests.RequestException as err:
                problem = str(err)
            if problem is None and not _looks_complete(tmp, asset["size"], name):
                problem = "download incomplete or not the file"
            if problem:
                log.warning("%s: %s, kept the old copy", key, problem)
                tmp.unlink(missing_ok=True)
                failed += 1
                in_a_row += 1
                if in_a_row >= FAILURES_IN_A_ROW:
                    log.error("%d downloads in a row failed: stopping", in_a_row)
                    stopped = True
                    break
                continue
            in_a_row = 0
            tmp.rename(path)
            manifest[key] = stamp
            fetched += 1
            time.sleep(0.2)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(manifest_path, json.dumps(manifest, indent=1, sort_keys=True))
        log.info(
            "%s: %d files on disk", tag, sum(k.startswith(tag + "/") for k in manifest)
        )
        if stopped:
            break
    log.info(
        "fetched %d files, %d failed, from %d releases", fetched, failed, len(releases)
    )
    if stopped or run_failed(fetched, failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
