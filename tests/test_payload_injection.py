"""Tests for the PYTHONPATH payload the Launcher injects into the Worker.

The Worker only becomes checkpointable because the interpreter auto-imports
``sitecustomize``, which imports ``fluidcr`` and installs the SIGUSR1 handler.
Python imports exactly ONE ``sitecustomize`` -- the first one on ``sys.path`` --
so the directory the Launcher prepends to ``PYTHONPATH`` must actually contain
that file, or an unrelated ``sitecustomize`` (Debian ships an empty one inside
the stdlib directory) wins and the Worker is silently left with SIG_DFL: the
checkpoint trigger then kills it with signal 10 instead of exit code 99.
"""

import os
import subprocess
import sys

import pytest

from fluidcr import launcher

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_payload_dir_contains_sitecustomize():
    """The injected directory must carry the bootstrap the Worker needs."""
    assert os.path.isfile(os.path.join(launcher._PAYLOAD_DIR, "sitecustomize.py"))


def test_payload_dir_holds_nothing_but_the_bootstrap():
    """The injected directory must not be an import root of its own.

    ``PYTHONPATH`` entries precede the standard library on ``sys.path``, so
    prepending a populated directory (site-packages, or the ``fluidcr`` package
    itself) would let its modules shadow stdlib names in every Worker.
    """
    entries = {
        name
        for name in os.listdir(launcher._PAYLOAD_DIR)
        if name != "__pycache__"
    }
    assert entries == {"sitecustomize.py"}


def test_build_env_prepends_the_payload_dir(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    env = launcher._build_env()
    assert env["PYTHONPATH"].split(os.pathsep) == [
        launcher._PAYLOAD_DIR,
        "/somewhere/else",
    ]


def test_worker_bootstraps_even_when_another_sitecustomize_shadows(tmp_path, monkeypatch):
    """End-to-end: a decoy ``sitecustomize`` earlier on the path must not win.

    Reproduces the Debian/Ubuntu system-interpreter layout, where an empty
    ``sitecustomize.py`` sits ahead of the directory FluidCR was installed into.
    """
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "sitecustomize.py").write_text("")

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(decoy), REPO_ROOT]))
    env = launcher._build_env()

    probe = (
        "import signal, sys;"
        "h = signal.getsignal(signal.SIGUSR1);"
        "print('fluidcr' in sys.modules, getattr(h, '__name__', h))"
    )
    # cwd is outside the repo so '' on sys.path cannot supply sitecustomize.py.
    out = subprocess.check_output(
        [sys.executable, "-c", probe],
        env=env,
        cwd=str(tmp_path),
        text=True,
    ).strip()

    assert out == "True _sigusr1_handler"


def test_worker_still_runs_the_displaced_sitecustomize(tmp_path, monkeypatch):
    """The hook FluidCR outranks must still run.

    Winning the ``sitecustomize`` race displaces whatever the interpreter would
    otherwise have executed. Debian's copy is empty, but conda's repairs
    ``sys.path`` for noarch packages installed under the wrong prefix, and
    dropping it would make those importable everywhere except inside a Worker.
    """
    displaced = tmp_path / "displaced"
    displaced.mkdir()
    (displaced / "sitecustomize.py").write_text(
        "import sys; sys.path.insert(0, %r)\n" % str(tmp_path / "repaired")
    )
    repaired = tmp_path / "repaired"
    repaired.mkdir()
    (repaired / "only_reachable_via_the_hook.py").write_text("MARKER = 'ran'\n")

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(displaced), REPO_ROOT]))
    env = launcher._build_env()

    probe = (
        "import sys, only_reachable_via_the_hook as m;"
        "print(m.MARKER, 'fluidcr' in sys.modules)"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", probe], env=env, cwd=str(tmp_path), text=True
    ).strip()

    assert out == "ran True"


@pytest.mark.skipif(not hasattr(os, "kill"), reason="POSIX only")
def test_signalled_worker_exits_with_the_snapshot_code(tmp_path, monkeypatch):
    """The trigger must produce exit code 99, never death by signal 10."""
    monkeypatch.setenv("PYTHONPATH", REPO_ROOT)
    env = launcher._build_env()
    env["FLUIDCR_CHECKPOINT_PATH"] = str(tmp_path / "latest.pt")

    proc = subprocess.Popen(
        [sys.executable, "-c", "import os, signal, time; os.kill(os.getpid(), signal.SIGUSR1); time.sleep(30)"],
        env=env,
        cwd=str(tmp_path),
    )
    assert proc.wait(timeout=60) == launcher.SNAPSHOT_EXIT_CODE
