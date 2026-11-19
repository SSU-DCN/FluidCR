"""Tests for ending the processes a Worker started before it exits for a checkpoint.

A Worker leaves with ``os._exit``, which skips interpreter shutdown. DataLoader
workers it forked after CUDA was initialised kept the GPU mapped after it was
gone, so the container dump taken at the Launcher's lock failed. Killing them
in turn tripped PyTorch's SIGCHLD handler, which raises on the main thread and
aborted the exit. No GPU required.
"""

import os
import select
import signal
import subprocess
import sys
import time

import pytest

import fluidcr
from fluidcr import _children, _gpu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCHER = "import sys; from fluidcr.launcher import main_cli; sys.exit(main_cli())"


def test_stop_descendants_survives_a_raising_sigchld_handler():
    """PyTorch's handler raises when a worker dies; it must not abort the cleanup.

    Runs in its own interpreter, which stands in for the Worker: the handler
    only fires for the caller's own children, and the cleanup kills every
    process below the caller.
    """
    script = (
        "import signal, subprocess, time\n"
        "from fluidcr import _children, _gpu\n"
        "def torch_like(signum, frame):\n"
        "    raise RuntimeError('DataLoader worker is killed by signal: Killed.')\n"
        "signal.signal(signal.SIGCHLD, torch_like)\n"
        "root = subprocess.Popen(['bash', '-c', 'sleep 300 & sleep 300; wait'])\n"
        "for _ in range(500):\n"
        "    if len(_gpu.descendants(root.pid)) >= 2: break\n"
        "    time.sleep(0.01)\n"
        "below = [root.pid, *_gpu.descendants(root.pid)]\n"
        "left = _children.stop_descendants(timeout=5)\n"
        "assert left == [], left\n"
        "assert all(_children.is_zombie(p) for p in below), below\n"
        "assert signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL\n"
        "print('ok', flush=True)\n"
    )
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_exit_for_checkpoint_exits_even_when_cleanup_fails(monkeypatch):
    exits = []

    def broken(timeout):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(_children, "stop_descendants", broken)
    monkeypatch.setattr(fluidcr.os, "_exit", exits.append)

    fluidcr.exit_for_checkpoint()

    assert exits == [fluidcr.EXIT_CODE]


def _start(tmp_path, worker_source):
    script = tmp_path / "worker.py"
    script.write_text(worker_source)
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT
    env["FLUIDCR_CHECKPOINT_DIR"] = str(tmp_path / "ckpt")
    env["FLUIDCR_REGISTRY_DIR"] = str(tmp_path / "registry")
    return subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, "--debug", sys.executable, "-u", str(script)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )


def _read_until(proc, marker, timeout=60):
    seen = ""
    deadline = time.monotonic() + timeout
    while marker not in seen:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            proc.kill()
            pytest.fail(f"never saw {marker!r}; output so far:\n{seen}")
        ready, _, _ = select.select([proc.stdout], [], [], remaining)
        if ready:
            line = proc.stdout.readline()
            if not line:
                pytest.fail(f"exited before {marker!r}; output:\n{seen}")
            seen += line
    return seen


def _pids_after(output, marker):
    line = next(l for l in output.splitlines() if l.startswith(marker))
    return [int(p) for p in line[len(marker):].split()]


def test_training_worker_subprocesses_are_gone_when_the_launcher_parks(tmp_path):
    """A training Worker (not an agent) ends a subprocess and its children too.

    A Worker without training state that has children is handled as a
    multi-process agent (fluidcr.agent), which already kills them; this one has
    a model and an optimizer, so it saves and exits itself.
    """
    pytest.importorskip("torch")
    proc = _start(tmp_path, (
        "import subprocess, time, torch\n"
        "model = torch.nn.Linear(4, 1)\n"
        "opt = torch.optim.SGD(model.parameters(), lr=0.01)\n"
        "child = subprocess.Popen(['bash', '-c', 'sleep 300 & sleep 300; wait'])\n"
        "time.sleep(0.5)\n"
        "print('CHILD-PIDS', child.pid, flush=True)\n"
        "while True:\n"
        "    loss = model(torch.randn(2, 4)).sum(); opt.zero_grad(); loss.backward(); opt.step()\n"
        "    time.sleep(0.01)\n"
    ))
    try:
        seen = _read_until(proc, "CHILD-PIDS")
        children = _pids_after(seen, "CHILD-PIDS ")
        below = _gpu.descendants(children[0])
        worker = _gpu.descendants(proc.pid)[0]
        os.kill(worker, signal.SIGUSR1)
        seen += _read_until(proc, "Waiting for controller", timeout=20)
        assert "Worker exited with code 99" in seen
        for pid in [*children, *below]:
            assert _children.is_zombie(pid), f"PID {pid} outlived the Worker"
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def test_dataloader_workers_are_gone_and_the_worker_parks(tmp_path):
    """The reported case: a training loop with DataLoader workers (CPU only)."""
    pytest.importorskip("torch")
    proc = _start(tmp_path, (
        "import os, time, torch\n"
        "from torch.utils.data import DataLoader, Dataset\n"
        "class DS(Dataset):\n"
        "    def __len__(self): return 100000\n"
        "    def __getitem__(self, i):\n"
        "        time.sleep(0.005)\n"
        "        return torch.randn(8)\n"
        "model = torch.nn.Linear(8, 1)\n"
        "opt = torch.optim.SGD(model.parameters(), lr=0.01)\n"
        "it = iter(DataLoader(DS(), batch_size=4, num_workers=2))\n"
        "next(it)\n"
        "print('LOADER-PIDS', *[w.pid for w in it._workers], flush=True)\n"
        "while True:\n"
        "    x = next(it)\n"
        "    loss = model(x).sum(); opt.zero_grad(); loss.backward(); opt.step()\n"
    ))
    try:
        seen = _read_until(proc, "LOADER-PIDS")
        workers = _pids_after(seen, "LOADER-PIDS ")
        worker = _gpu.descendants(proc.pid)[0]
        os.kill(worker, signal.SIGUSR1)
        seen += _read_until(proc, "Waiting for controller")
        assert "Worker exited with code 99" in seen
        assert "DataLoader worker" not in seen
        for pid in workers:
            assert _children.is_zombie(pid), f"DataLoader worker {pid} outlived the Worker"
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
