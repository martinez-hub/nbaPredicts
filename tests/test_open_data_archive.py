"""Open datasets archive (scripts/open_data_archive.py), with a stub session
and a stub git: no network, no git run."""

from __future__ import annotations

import json
import subprocess

import pytest
import requests

from .archive_stubs import StubSession, answer, exit_code, load


@pytest.fixture()
def od(tmp_path, monkeypatch):
    mod = load("open_data_archive")
    monkeypatch.setattr(mod, "OUT", tmp_path / "open")
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(mod, "HF_DATASETS", {"a/one": "cc0-1.0", "b/two": "cc0-1.0"})
    monkeypatch.setattr(mod, "REPOS", ("c/three",))
    return mod


class Git:
    """Stands in for subprocess.run: records each git command; the ones
    named in ``fail`` exit 1."""

    def __init__(self, fail=()):
        self.fail, self.commands = set(fail), []

    def __call__(self, cmd, **kwargs):
        self.commands.append(cmd)
        verb = cmd[3] if cmd[1] == "-C" else cmd[1]
        code = 1 if verb in self.fail else 0
        return subprocess.CompletedProcess(cmd, code, "", "fatal: refusing\n")


def hf(revision="r1", licence="cc0-1.0", failing=()):
    def route(method, url, params):
        name = url.split("/api/datasets/")[-1]
        if name in failing:
            return failing[name]
        info = {
            "sha": revision,
            "cardData": {"license": licence},
            "siblings": [{"rfilename": "data.csv"}],
        }
        if "/api/datasets/" in url:
            return answer(200, json.dumps(info).encode())
        return answer(200, b"x,y\n1,2\n")

    return route


def run(od, monkeypatch, route, git):
    session = StubSession(route)
    monkeypatch.setattr(od.requests, "Session", lambda: session)
    monkeypatch.setattr(od.subprocess, "run", git)
    return exit_code(od.main), session


def clone_exists(od):
    (od.OUT / "github" / "c__three").mkdir(parents=True)


def test_everything_current_exits_0(od, monkeypatch):
    clone_exists(od)
    code, session = run(od, monkeypatch, hf(), Git())
    assert code == 0
    saved = od.OUT / "huggingface" / "a__one" / "data.csv"
    assert saved.read_bytes() == b"x,y\n1,2\n"
    code, session = run(od, monkeypatch, hf(), Git())
    assert code == 0
    assert all("/api/datasets/" in url for _, url, _ in session.calls)


def test_an_error_status_from_hugging_face_is_a_failure(od, monkeypatch, caplog):
    clone_exists(od)
    refused = answer(401, json.dumps({"error": "Unauthorized"}).encode())
    code, session = run(od, monkeypatch, hf(failing={"a/one": refused}), Git())
    assert code == 1
    # Reported as the error it is, not as a licence change.
    assert "401 Client Error" in caplog.text and "licence is now" not in caplog.text
    assert (od.OUT / "huggingface" / "b__two" / "data.csv").exists()


def test_one_unreachable_source_does_not_skip_the_rest(od, monkeypatch):
    clone_exists(od)
    down = requests.ConnectionError("no route")
    git = Git()
    code, _ = run(od, monkeypatch, hf(failing={"a/one": down}), git)
    assert code == 1
    assert (od.OUT / "huggingface" / "b__two" / "data.csv").exists()
    assert git.commands


def test_a_changed_licence_is_a_failure(od, monkeypatch):
    clone_exists(od)
    code, _ = run(od, monkeypatch, hf(licence="cc-by-nc-4.0"), Git())
    assert code == 1
    assert not (od.OUT / "huggingface").exists()


def test_a_shallow_clone_follows_the_remote_with_fetch_and_reset(od, monkeypatch):
    clone_exists(od)
    git = Git()
    code, _ = run(od, monkeypatch, hf(), git)
    assert code == 0
    verbs = [cmd[3:] for cmd in git.commands]
    assert verbs == [
        ["fetch", "-q", "--depth", "1", "origin", "HEAD"],
        ["reset", "-q", "--hard", "FETCH_HEAD"],
    ]


def test_a_failed_git_sync_is_a_failure(od, monkeypatch):
    clone_exists(od)
    code, _ = run(od, monkeypatch, hf(), Git(fail={"fetch"}))
    assert code == 1


def test_a_failed_clone_is_a_failure(od, monkeypatch):
    code, _ = run(od, monkeypatch, hf(), Git(fail={"clone"}))
    assert code == 1


def test_a_new_repository_is_cloned_into_its_folder(od, monkeypatch):
    git = Git()
    code, _ = run(od, monkeypatch, hf(), git)
    assert code == 0
    (clone,) = [cmd for cmd in git.commands if "clone" in cmd]
    assert clone[-2:] == [
        "https://github.com/c/three.git",
        str(od.OUT / "github" / "c__three"),
    ]


def test_a_disk_error_on_one_source_does_not_stop_the_rest(od, monkeypatch):
    clone_exists(od)
    blocker = od.OUT / "huggingface" / "a__one"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("")  # a file where the dataset's folder goes
    git = Git()
    code, _ = run(od, monkeypatch, hf(), git)
    assert code == 1
    assert (od.OUT / "huggingface" / "b__two" / "data.csv").exists()
    assert git.commands
