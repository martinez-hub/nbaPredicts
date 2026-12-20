"""Version stamps of the Kaggle and open-data archives
(scripts/kaggle_archive.py, scripts/open_data_archive.py), with a stub
session: no network, no credentials read."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from .archive_stubs import StubSession, answer, load

META = {"licenseName": "CC0-1.0", "lastUpdated": "2026-12-01"}


def a_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.csv", "x,y\n1,2\n")
    return buf.getvalue()


def kaggle_route(method, url, params):
    if "/datasets/view/" in url:
        return answer(200, json.dumps(META).encode())
    return answer(200, a_zip())


@pytest.fixture()
def ka(tmp_path, monkeypatch):
    mod = load("kaggle_archive")
    monkeypatch.setattr(mod, "OUT", tmp_path / "kaggle")
    return mod


def disk_error(fd):
    raise OSError("disk full")


def test_a_cut_off_kaggle_stamp_reads_as_absent(ka):
    folder = ka.OUT / "a__b"
    folder.mkdir(parents=True)
    stamp = folder / "kaggle_version.json"
    stamp.write_text('{"lastUpdated": "2026')
    ka.archive(StubSession(kaggle_route), "a/b", "CC0")
    assert json.loads(stamp.read_text()) == {
        "lastUpdated": "2026-12-01",
        "licence": "CC0-1.0",
    }
    assert (folder / "files" / "a.csv").exists()


def test_a_failed_kaggle_stamp_write_keeps_the_old_stamp(ka, monkeypatch):
    folder = ka.OUT / "a__b"
    folder.mkdir(parents=True)
    stamp = folder / "kaggle_version.json"
    old = json.dumps({"lastUpdated": "2026-11-01", "licence": "CC0-1.0"})
    stamp.write_text(old)
    monkeypatch.setattr("os.fsync", disk_error)
    with pytest.raises(OSError, match="disk full"):
        ka.archive(StubSession(kaggle_route), "a/b", "CC0")
    assert stamp.read_text() == old


def hf_route(method, url, params):
    if "/api/datasets/" in url:
        info = {
            "sha": "r2",
            "cardData": {"license": "cc0-1.0"},
            "siblings": [{"rfilename": "d.csv"}],
        }
        return answer(200, json.dumps(info).encode())
    return answer(200, b"x\n")


@pytest.fixture()
def od(tmp_path, monkeypatch):
    mod = load("open_data_archive")
    monkeypatch.setattr(mod, "OUT", tmp_path / "open")
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    return mod


def test_an_unreadable_open_data_stamp_reads_as_absent(od):
    folder = od.OUT / "huggingface" / "a__one"
    folder.mkdir(parents=True)
    (folder / ".revision").write_bytes(b"\xff\xfe\x00r")
    od.hf_dataset(StubSession(hf_route), "a/one", "cc0-1.0")
    assert (folder / ".revision").read_text() == "r2"
    assert (folder / "d.csv").read_bytes() == b"x\n"


def test_a_failed_open_data_stamp_write_keeps_the_old_stamp(od, monkeypatch):
    folder = od.OUT / "huggingface" / "a__one"
    folder.mkdir(parents=True)
    (folder / ".revision").write_text("r1")
    synced = []

    def stamp_disk_error(fd):  # the data file is written; the stamp is not
        synced.append(fd)
        if len(synced) > 1:
            raise OSError("disk full")

    monkeypatch.setattr("os.fsync", stamp_disk_error)
    with pytest.raises(OSError, match="disk full"):
        od.hf_dataset(StubSession(hf_route), "a/one", "cc0-1.0")
    assert (folder / "d.csv").read_bytes() == b"x\n"
    assert (folder / ".revision").read_text() == "r1"
