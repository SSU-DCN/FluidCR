"""Test the HAMi shared-region seed that ``fluidcr-ctrl resume`` runs first.

A fake ``nvidia-smi`` stands in for libvgpu: it creates the file named by
``CUDA_DEVICE_MEMORY_SHARED_CACHE`` and records the limit it was started with,
which is what the real first CUDA process does.

No torch and no GPU required.

    pytest tests/test_hami_seed.py
"""

import os
import stat
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import ctrl  # noqa: E402
from fluidcr import hami  # noqa: E402

_FAKE_NVIDIA_SMI = """#!/bin/sh
echo "$CUDA_DEVICE_MEMORY_LIMIT_0" > "$CUDA_DEVICE_MEMORY_SHARED_CACHE"
echo "noise on stdout"
echo "noise on stderr" >&2
exit ${FAKE_RC:-0}
"""


def _setup(tmp_path, monkeypatch, own, pid1=None, limit="16384m"):
    """Lay out a container: an exec env, PID 1's env and a fake nvidia-smi."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    smi.write_text(_FAKE_NVIDIA_SMI)
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")

    environ = tmp_path / "environ"
    entries = [b"HOME=/home/jovyan"]
    if pid1 is not None:
        entries.append(f"CUDA_DEVICE_MEMORY_SHARED_CACHE={pid1}".encode())
        entries.append(b"CUDA_DEVICE_MEMORY_LIMIT_0=8192m")
    environ.write_bytes(b"\0".join(entries) + b"\0")
    monkeypatch.setattr(hami, "_PID1_ENVIRON", str(environ))

    if own is None:
        monkeypatch.delenv("CUDA_DEVICE_MEMORY_SHARED_CACHE", raising=False)
    else:
        monkeypatch.setenv("CUDA_DEVICE_MEMORY_SHARED_CACHE", own)
    monkeypatch.setenv("CUDA_DEVICE_MEMORY_LIMIT_0", limit)


def test_restored_pod_is_seeded_with_current_limits(tmp_path, monkeypatch, capsys):
    region = tmp_path / "gen0-uid_kernel" / "gen0.cache"
    region.parent.mkdir()
    _setup(tmp_path, monkeypatch, own=str(region), pid1=str(region))

    hami.seed_shared_region()

    assert region.read_text().strip() == "16384m"
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_older_crio_seeds_the_path_of_pid1(tmp_path, monkeypatch):
    old = tmp_path / "gen0-uid_kernel" / "gen0.cache"
    old.parent.mkdir()
    new = tmp_path / "gen1-uid_kernel" / "gen1.cache"
    _setup(tmp_path, monkeypatch, own=str(new), pid1=str(old))

    hami.seed_shared_region()

    assert old.read_text().strip() == "16384m"
    assert not new.exists()


def test_existing_region_is_left_alone(tmp_path, monkeypatch):
    region = tmp_path / "uid_kernel" / "c.cache"
    region.parent.mkdir()
    region.write_text("created by the worker\n")
    _setup(tmp_path, monkeypatch, own=str(region), pid1=str(region))

    hami.seed_shared_region()

    assert region.read_text() == "created by the worker\n"


def test_no_hami_does_nothing(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, own=None)
    monkeypatch.setenv("PATH", "/nonexistent")

    hami.seed_shared_region()


def test_unreadable_pid1_falls_back_to_own_path(tmp_path, monkeypatch):
    region = tmp_path / "uid_kernel" / "c.cache"
    region.parent.mkdir()
    _setup(tmp_path, monkeypatch, own=str(region))
    monkeypatch.setattr(hami, "_PID1_ENVIRON", str(tmp_path / "missing"))

    hami.seed_shared_region()

    assert region.read_text().strip() == "16384m"


def test_failed_seed_warns(tmp_path, monkeypatch, capsys):
    region = tmp_path / "missing-dir" / "c.cache"
    _setup(tmp_path, monkeypatch, own=str(region), pid1=str(region))
    monkeypatch.setenv("FAKE_RC", "139")

    hami.seed_shared_region()

    assert "WARNING" in capsys.readouterr().err


def test_resume_seeds_before_releasing_locks(tmp_path, monkeypatch):
    region = tmp_path / "uid_kernel" / "c.cache"
    region.parent.mkdir()
    _setup(tmp_path, monkeypatch, own=str(region), pid1=str(region))

    lock = tmp_path / "ckpt" / "68" / "lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("")
    monkeypatch.setattr(ctrl, "_BASE_DIR", str(tmp_path / "ckpt"))

    seen = []
    real_seed = ctrl.seed_shared_region

    def recording_seed():
        seen.append(lock.exists())
        real_seed()

    monkeypatch.setattr(ctrl, "seed_shared_region", recording_seed)

    assert ctrl.main_cli(["resume", "--ppid", "68"]) == 0
    assert seen == [True]
    assert region.exists()
    assert not lock.exists()
