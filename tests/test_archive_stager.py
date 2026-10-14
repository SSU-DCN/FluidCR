"""Test the archive stager that moves kubelet archives onto shared storage.

    pytest tests/test_archive_stager.py
"""

import json
import os
import sys
import threading
import urllib.error
import urllib.request

import pytest

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "deploy",
        "archive-stager",
    ),
)

import archive_stager as stager  # noqa: E402

# The kubelet stamps names with an RFC 3339 time; colons are left out here only
# so the suite also runs on filesystems that refuse them.
ARCHIVE = "checkpoint-jovyan-abc_enterprise-gateway-k-2026-09-28T100000.tar"


@pytest.fixture
def dirs(tmp_path):
    source = tmp_path / "kubelet"
    storage = tmp_path / "storage"
    source.mkdir()
    storage.mkdir()
    (source / ARCHIVE).write_bytes(b"x" * 1000)
    return str(source), str(storage)


class TestResolveSource:
    def test_accepts_an_archive_in_the_kubelet_directory(self, dirs):
        source, _ = dirs
        path = os.path.join(source, ARCHIVE)
        assert stager.resolve_source(source, path) == os.path.realpath(path)

    @pytest.mark.parametrize("name", ["", "relative.tar"])
    def test_refuses_a_non_absolute_path(self, dirs, name):
        with pytest.raises(stager.Refused):
            stager.resolve_source(dirs[0], name)

    def test_refuses_a_file_outside_the_directory(self, dirs, tmp_path):
        outside = tmp_path / "other.tar"
        outside.write_bytes(b"x")
        with pytest.raises(stager.Refused):
            stager.resolve_source(dirs[0], str(outside))

    def test_refuses_a_traversal_out_of_the_directory(self, dirs, tmp_path):
        (tmp_path / "other.tar").write_bytes(b"x")
        with pytest.raises(stager.Refused):
            stager.resolve_source(dirs[0], os.path.join(dirs[0], "..", "other.tar"))

    def test_refuses_a_missing_archive(self, dirs):
        with pytest.raises(stager.Refused):
            stager.resolve_source(dirs[0], os.path.join(dirs[0], "missing.tar"))

    def test_refuses_anything_but_a_tar(self, dirs):
        path = os.path.join(dirs[0], "notes.txt")
        open(path, "w").close()
        with pytest.raises(stager.Refused):
            stager.resolve_source(dirs[0], path)


class TestResolveDest:
    def test_joins_under_the_storage_root(self, dirs):
        _, storage = dirs
        target = stager.resolve_dest(storage, "fluidcr/eg/ckpt-1.tar")
        assert target == os.path.join(os.path.realpath(storage), "fluidcr", "eg", "ckpt-1.tar")

    @pytest.mark.parametrize(
        "dest",
        ["", "/abs/ckpt.tar", "../ckpt.tar", "fluidcr/../../ckpt.tar", "a//b.tar", "./a.tar", "a\\b.tar", "ckpt.zip"],
    )
    def test_refuses_anything_that_could_escape_or_is_not_a_tar(self, dirs, dest):
        with pytest.raises(stager.Refused):
            stager.resolve_dest(dirs[1], dest)


class TestStage:
    def test_moves_the_archive_and_drops_the_source(self, dirs):
        source, storage = dirs
        src = os.path.join(source, ARCHIVE)
        target = stager.resolve_dest(storage, "fluidcr/eg/ckpt-1.tar")

        assert stager.stage(src, target, remove_source=True) == 1000
        assert open(target, "rb").read() == b"x" * 1000
        assert not os.path.exists(src)
        assert os.listdir(os.path.dirname(target)) == ["ckpt-1.tar"]

    def test_can_keep_the_source(self, dirs):
        source, storage = dirs
        src = os.path.join(source, ARCHIVE)
        stager.stage(src, stager.resolve_dest(storage, "a.tar"), remove_source=False)
        assert os.path.exists(src)

    def test_a_failed_copy_leaves_neither_target_nor_partial(self, dirs, monkeypatch):
        source, storage = dirs
        target = stager.resolve_dest(storage, "fluidcr/a.tar")

        def broken(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(stager.shutil, "copyfileobj", broken)
        with pytest.raises(OSError):
            stager.stage(os.path.join(source, ARCHIVE), target, remove_source=True)
        assert os.listdir(os.path.dirname(target)) == []
        assert os.path.exists(os.path.join(source, ARCHIVE))


class TestDelete:
    def test_reports_whether_anything_was_removed(self, dirs):
        target = stager.resolve_dest(dirs[1], "a.tar")
        open(target, "wb").close()
        assert stager.delete(target) is True
        assert stager.delete(target) is False


@pytest.fixture
def server(dirs):
    source, storage = dirs
    httpd, _ = stager.build_server(0, source, storage, "s3cret")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", source, storage
    httpd.shutdown()


def call(url, body=None, token="s3cret"):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


class TestHttp:
    def test_healthz_needs_no_token(self, server):
        assert call(server[0] + "/healthz", token="") == (200, {"status": "ok"})

    def test_stage_then_delete(self, server):
        url, source, storage = server
        body = {"source": os.path.join(source, ARCHIVE), "dest": "fluidcr/eg/ckpt-1.tar"}

        assert call(url + "/stage", body) == (200, {"dest": "fluidcr/eg/ckpt-1.tar", "bytes": 1000})
        assert os.path.isfile(os.path.join(storage, "fluidcr", "eg", "ckpt-1.tar"))
        assert call(url + "/delete", {"dest": "fluidcr/eg/ckpt-1.tar"}) == (200, {"deleted": True})

    @pytest.mark.parametrize("token", ["", "wrong"])
    def test_refuses_a_caller_without_the_token(self, server, token):
        url, source, _ = server
        status, _ = call(url + "/stage", {"source": os.path.join(source, ARCHIVE), "dest": "a.tar"}, token=token)
        assert status == 401
        assert os.path.exists(os.path.join(source, ARCHIVE))

    def test_a_refused_path_is_a_400(self, server):
        status, body = call(server[0] + "/delete", {"dest": "../escape.tar"})
        assert status == 400
        assert "dest" in body["error"]


def test_main_refuses_to_start_without_a_token(monkeypatch):
    monkeypatch.delenv("STAGER_TOKEN", raising=False)
    assert stager.main() == 2
