"""Test the in-memory checkpoint handover between Launcher and Worker.

The checkpoint crosses the process boundary twice per migration round: the
Worker saves it just before it dies, and the next Worker loads it just after it
is spawned. Both hops used to go through the file on the shared volume, and a
round paid for a volume round trip it did not need.

One anonymous in-memory file now spans the whole round. The Launcher opens it
before the spawn, the Worker checkpoints into it, and the Launcher holds it open
across the snapshot so the same descriptor is what the returning Worker loads
from -- no copy at either end, and never 2x the checkpoint in memory.

Runs a real Launcher-Worker loop over a real subprocess. No GPU required.

    pytest tests/test_memfd_handover.py
"""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import _config, ctrl, launcher  # noqa: E402

PAYLOAD = b"FLUIDCR-WEIGHTS-" * 4096


def _worker_script(tmp_path, body: str) -> str:
    script = tmp_path / "worker.py"
    script.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r})\n"
        "from fluidcr import _config\n"
        f"PAYLOAD = {PAYLOAD!r}\n"
        f"{body}\n"
    )
    return str(script)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Point the Launcher at a throwaway checkpoint path and neutralise the lock."""
    ckpt = tmp_path / "rank1" / "latest.pt"
    ckpt.parent.mkdir(parents=True)
    monkeypatch.setattr(launcher, "CHECKPOINT_PATH", str(ckpt))
    monkeypatch.setattr(launcher, "LOCK_PATH", str(ckpt.parent / "lock"))
    monkeypatch.setattr(launcher, "ensure_api_server_started", lambda: None)
    monkeypatch.setattr(ctrl, "_WORKER_REGISTRY_DIR", str(tmp_path / "workers"))
    # Standing in for the controller: the lock is removed the moment it is seen.
    monkeypatch.setattr(launcher, "_wait_for_lock_removal", lambda: None)
    monkeypatch.setattr(launcher, "DEBUG", True)
    return ckpt


def test_worker_saves_into_memory_and_the_volume_stays_untouched(paths, tmp_path):
    """One round: the Worker checkpoints, and nothing is written to the volume."""
    ckpt = paths
    script = _worker_script(
        tmp_path,
        "fd = _config.inherited_fd(_config.SAVE_FD_ENV)\n"
        "assert fd is not None, 'Launcher did not pass a save descriptor'\n"
        "os.write(fd, PAYLOAD)\n"
        "raise SystemExit(99 if os.environ.get('ROUND') != '2' else 0)\n",
    )

    env_round = {"n": 0}
    real_spawn = launcher._spawn_worker

    def counting_spawn(command, env, save_fd=None, resume_fd=None):
        env_round["n"] += 1
        env = {**env, "ROUND": str(env_round["n"])}
        return real_spawn(command, env, save_fd, resume_fd)

    launcher._spawn_worker = counting_spawn
    try:
        rc = launcher.main([sys.executable, script])
    finally:
        launcher._spawn_worker = real_spawn

    assert rc == 0
    assert not ckpt.exists(), "the checkpoint reached the volume, defeating the handover"


def test_next_worker_loads_the_bytes_the_previous_one_saved(paths, tmp_path):
    """Two rounds: what round one saved is what round two is handed."""
    seen = tmp_path / "seen.bin"
    script = _worker_script(
        tmp_path,
        "if os.environ.get('ROUND') == '1':\n"
        "    from fluidcr.launcher import _seal_checkpoint\n"
        "    fd = _config.inherited_fd(_config.SAVE_FD_ENV)\n"
        "    os.write(fd, PAYLOAD)\n"
        "    _seal_checkpoint(fd)\n"
        "    raise SystemExit(99)\n"
        "with _config.open_checkpoint() as stream:\n"
        "    assert stream is not None, 'no checkpoint was handed to round 2'\n"
        f"    open({str(seen)!r}, 'wb').write(stream.read())\n"
        "raise SystemExit(0)\n",
    )

    env_round = {"n": 0}
    real_spawn = launcher._spawn_worker

    def counting_spawn(command, env, save_fd=None, resume_fd=None):
        env_round["n"] += 1
        env = {**env, "ROUND": str(env_round["n"])}
        return real_spawn(command, env, save_fd, resume_fd)

    launcher._spawn_worker = counting_spawn
    try:
        rc = launcher.main([sys.executable, script])
    finally:
        launcher._spawn_worker = real_spawn

    assert rc == 0
    assert seen.read_bytes() == PAYLOAD


def test_the_handover_is_released_once_the_weights_are_loaded(monkeypatch):
    """The Worker drops the descriptor, so the memory does not outlive the load."""
    fd = launcher._memfd_create("fluidcr-test")
    os.write(fd, PAYLOAD)
    monkeypatch.setenv(_config.RESUME_FD_ENV, str(fd))

    with _config.open_checkpoint() as stream:
        assert stream.read() == PAYLOAD

    _config.release_checkpoint_handover()

    assert _config.inherited_fd(_config.RESUME_FD_ENV) is None
    with pytest.raises(OSError):
        os.fstat(fd)


def test_a_missing_handover_falls_back_to_the_volume(tmp_path, monkeypatch):
    """An unusable descriptor degrades to the file instead of losing the round."""
    ckpt = tmp_path / "latest.pt"
    ckpt.write_bytes(PAYLOAD)
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", str(ckpt))
    monkeypatch.setenv(_config.RESUME_FD_ENV, "4096")  # never opened

    with _config.open_checkpoint() as stream:
        assert stream.read() == PAYLOAD


def test_memfd_works_without_the_os_wrapper(monkeypatch):
    """Interpreters built against an old sysroot lack os.memfd_create.

    Anaconda is one, and it is what the demo images run, so this path is the
    normal case there rather than an exotic fallback.
    """
    monkeypatch.delattr(os, "memfd_create", raising=False)
    assert not hasattr(os, "memfd_create")

    fd = launcher._memfd_create("fluidcr-test-ctypes")
    try:
        os.write(fd, PAYLOAD)
        os.lseek(fd, 0, os.SEEK_SET)
        assert os.read(fd, len(PAYLOAD)) == PAYLOAD
        assert "memfd:fluidcr-test-ctypes" in os.readlink(f"/proc/self/fd/{fd}")
    finally:
        os.close(fd)


def test_a_failed_read_still_releases_the_handover(monkeypatch):
    """A read that raises must not leave the checkpoint pinned in memory.

    The Worker holds the last reference by then, so returning without closing
    would hold the whole checkpoint for the rest of the training run -- hours,
    for a payload the run has already given up on.
    """
    from fluidcr.backends import pytorch as backend

    # Keeps the test free of torch: the read is stubbed out before it is used.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    fd = launcher._memfd_create("fluidcr-test-bad")
    os.write(fd, b"not a checkpoint")
    monkeypatch.setenv(_config.RESUME_FD_ENV, str(fd))
    monkeypatch.setattr(backend, "_checkpoint_loaded", False)

    def _boom():
        raise RuntimeError("truncated checkpoint")

    monkeypatch.setattr(backend, "_read_checkpoint", _boom)
    backend._try_load_checkpoint()

    with pytest.raises(OSError):
        os.fstat(fd)


def test_an_empty_descriptor_means_the_worker_saved_elsewhere(monkeypatch):
    """The Launcher hands the descriptor on only when it holds something.

    A Worker with no descriptor saves to CHECKPOINT_PATH, and the next one has
    to read it from there rather than from an empty handover.
    """
    monkeypatch.setattr(launcher, "DEBUG", False)

    written = launcher._memfd_create("fluidcr-test")
    empty = launcher._memfd_create("fluidcr-test-empty")
    try:
        os.write(written, PAYLOAD)
        launcher._seal_checkpoint(written)
        assert launcher._checkpoint_held(written) is True
        assert launcher._checkpoint_held(empty) is False
        assert launcher._checkpoint_held(None) is False
    finally:
        os.close(written)
        os.close(empty)
