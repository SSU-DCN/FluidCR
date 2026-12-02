"""Tests for the DeepSpeed integration and multi-process launchers as the Worker.

DeepSpeed itself is replaced by a stub package whose engine has the parts
FluidCR relies on (``initialize``, ``step`` with gradient accumulation,
``global_steps``/``micro_steps``, ``save_checkpoint``/``load_checkpoint``) and
builds its optimizer inside the engine, as DeepSpeed does. Runs on CPU; torch
is required, DeepSpeed and a GPU are not.
"""

import os
import re
import signal
import subprocess
import sys
import textwrap
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from fluidcr import _config, agent, launcher  # noqa: E402

LAUNCHER = "import sys; from fluidcr.launcher import main_cli; sys.exit(main_cli())"


# ---------------------------------------------------------------------------
# Handover descriptor
# ---------------------------------------------------------------------------


def test_inherited_fd_rejects_a_reused_descriptor_number(monkeypatch, tmp_path):
    # A rank below `deepspeed`/torchrun inherits the variable, not the memfd;
    # the number may name any file it opened itself.
    with open(tmp_path / "unrelated", "wb") as fh:
        monkeypatch.setenv(_config.SAVE_FD_ENV, str(fh.fileno()))
        assert _config.inherited_fd(_config.SAVE_FD_ENV) is None


def test_inherited_fd_accepts_the_launchers_memfd(monkeypatch):
    fd = launcher._memfd_create("fluidcr-checkpoint")
    try:
        monkeypatch.setenv(_config.SAVE_FD_ENV, str(fd))
        assert _config.inherited_fd(_config.SAVE_FD_ENV) == fd
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Agent: which processes get the forwarded signal
# ---------------------------------------------------------------------------

_HANDLER = "import signal, time\nsignal.signal(signal.SIGUSR1, lambda *a: None)\ntime.sleep(30)"


def _wait_for(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    return predicate()


def test_targets_are_nearest_handlers_through_shells():
    direct = subprocess.Popen([sys.executable, "-c", _HANDLER])
    shell = subprocess.Popen(["/bin/sh", "-c", f"{sys.executable} -c '{_HANDLER}'; true"])
    plain = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        found = _wait_for(lambda: len(agent.targets()) == 2 and agent.targets())
        assert direct.pid in found
        assert shell.pid not in found  # the shell does not handle SIGUSR1 ...
        assert plain.pid not in found
        nested = [pid for pid in found if pid != direct.pid]
        assert len(nested) == 1  # ... the python below it does
    finally:
        for p in (direct, shell, plain):
            p.kill()
            p.wait()


def test_forks_of_the_agent_are_never_targets():
    # DataLoader workers are forks of the training script (same command line).
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child
        signal.signal(signal.SIGUSR1, lambda *a: None)
        time.sleep(30)
        os._exit(0)
    try:
        time.sleep(0.5)
        assert pid not in agent.targets()
    finally:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)


def test_a_process_with_training_state_is_not_an_agent(monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", _HANDLER])
    try:
        _wait_for(lambda: agent.targets())
        monkeypatch.setattr(agent, "has_training_state", lambda: False)
        assert agent.is_agent()
        monkeypatch.setattr(agent, "has_training_state", lambda: True)
        assert not agent.is_agent()
    finally:
        child.kill()
        child.wait()


# ---------------------------------------------------------------------------
# End to end under the real Launcher
# ---------------------------------------------------------------------------


def _start_launcher(tmp_path, command, extra_env=None, pythonpath=()):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([REPO_ROOT, *pythonpath])
    env["FLUIDCR_CHECKPOINT_PATH"] = str(tmp_path / "job" / "latest.pt")
    env["FLUIDCR_REGISTRY_DIR"] = str(tmp_path / "registry")
    env["FLUIDCR_CTRL_PORT"] = "0"
    env.update(extra_env or {})
    log = open(tmp_path / "launcher.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, "--debug", *command],
        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    return proc, tmp_path / "launcher.log"


def _stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    proc.wait()


def _worker_pid(tmp_path):
    reg = tmp_path / "registry"
    entries = list(reg.iterdir()) if reg.is_dir() else []
    return int(entries[0].read_text()) if entries else None


# Like deepspeed.launcher.launch: two ranks, and one rank exiting non-zero
# makes the monitor kill the other. Each rank is a bare interpreter: FluidCR
# is loaded there through the Launcher's PYTHONPATH bootstrap.
_TREE = textwrap.dedent("""
    import subprocess, sys, time
    rank = "import time\\nfor _ in range(600): time.sleep(0.1)"
    kids = [subprocess.Popen([sys.executable, "-u", "-c", rank]) for _ in range(2)]
    while True:
        codes = [k.poll() for k in kids]
        for code in codes:
            if code not in (None, 0):
                for k in kids:
                    k.kill()
                print("MONITOR killed the ranks after exit code", code, flush=True)
                sys.exit(code)
        if all(code == 0 for code in codes):
            sys.exit(0)
        time.sleep(0.2)
""")


def test_launcher_tree_as_worker_parks_after_every_rank(tmp_path):
    script = tmp_path / "tree.py"
    script.write_text(_TREE)
    proc, log = _start_launcher(tmp_path, [sys.executable, "-u", str(script)])
    try:
        worker = _wait_for(lambda: _worker_pid(tmp_path))
        assert worker
        assert _wait_for(lambda: len(agent.targets(worker)) == 2)
        os.kill(worker, signal.SIGUSR1)
        lock = tmp_path / "job" / "lock"
        assert _wait_for(lambda: lock.exists(), timeout=30), log.read_text()
        text = log.read_text()
        assert "forwarding the checkpoint" in text
        assert re.search(r"ranks done \(\{\d+: 99, \d+: 99\}\); exiting with 99", text), text
        assert "MONITOR" not in text
        assert "Worker exited with code 99" in text
    finally:
        _stop(proc)


# ---------------------------------------------------------------------------
# DeepSpeed engine, end to end
# ---------------------------------------------------------------------------

_STUB_INIT = textwrap.dedent("""
    from deepspeed.runtime.engine import DeepSpeedEngine

    def initialize(model=None, config=None, **kwargs):
        engine = DeepSpeedEngine(model, config or {})
        return engine, engine.optimizer, None, None
""")

_STUB_ENGINE = textwrap.dedent("""
    import os
    import torch

    class DeepSpeedEngine(torch.nn.Module):
        def __init__(self, model, config):
            super().__init__()
            self.module = model
            # Built inside the engine, like DeepSpeed's basic optimizer.
            self.optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
            self.gas = config.get("gradient_accumulation_steps", 1)
            self.global_steps = 0
            self.micro_steps = 0
            self.device = torch.device("cpu")

        def forward(self, x):
            return self.module(x)

        def backward(self, loss):
            (loss / self.gas).backward()

        def gradient_accumulation_steps(self):
            return self.gas

        def step(self):
            if (self.micro_steps + 1) % self.gas == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.global_steps += 1
            self.micro_steps += 1

        def save_checkpoint(self, save_dir, tag=None, client_state={}, save_latest=True, **kwargs):
            os.makedirs(os.path.join(save_dir, tag), exist_ok=True)
            torch.save({"module": self.module.state_dict(), "optimizer": self.optimizer.state_dict(),
                        "global_steps": self.global_steps}, os.path.join(save_dir, tag, "state.pt"))
            return True

        def load_checkpoint(self, load_dir, tag=None, **kwargs):
            path = os.path.join(load_dir, tag, "state.pt")
            if not os.path.isfile(path):
                return None, None
            state = torch.load(path, weights_only=False)
            self.module.load_state_dict(state["module"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.global_steps = state["global_steps"]
            return path, {}
""")

# 16 batches per epoch, 2 micro-batches per optimizer step. SIGNAL_AT is an odd
# micro step: one rank saves at once, as of the last accumulation boundary (or
# waits for the next one with FLUIDCR_IMMEDIATE_CHECKPOINT=0).
_TRAIN = textwrap.dedent("""
    import os, signal
    import torch
    import deepspeed
    from fluidcr.backends import pytorch as fluidcr_pt
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    data = TensorDataset(torch.randn(64, 4), torch.randn(64, 1))
    loader = DataLoader(data, batch_size=4)
    model = torch.nn.Linear(4, 1)
    engine, _, _, _ = deepspeed.initialize(model=model, config={"gradient_accumulation_steps": 2})
    print("TRACKED_OPTIMIZERS", len(fluidcr_pt._live_refs(fluidcr_pt._tracked_optimizers)), flush=True)
    signal_at = int(os.environ.get("SIGNAL_AT", "0"))
    for epoch in range(4):
        for step, (x, y) in enumerate(loader):
            if step == 0 or (epoch, step) == (1, 3):
                print("EPOCH", epoch, "STEP", step, "MICRO", engine.micro_steps, flush=True)
            loss = ((engine(x) - y) ** 2).mean()
            engine.backward(loss)
            engine.step()
            # Once: a save before the boundary brings micro step 21 back.
            marker = os.path.join(os.path.dirname(os.environ["FLUIDCR_CHECKPOINT_PATH"]), "signalled")
            if engine.micro_steps == signal_at and not os.path.exists(marker):
                os.makedirs(os.path.dirname(marker), exist_ok=True)
                open(marker, "w").close()
                os.kill(os.getpid(), signal.SIGUSR1)
    print("FINAL", engine.global_steps, engine.micro_steps,
          [round(v, 6) for v in model.weight.flatten().tolist()], flush=True)
""")


def _stub_and_script(tmp_path):
    stub = tmp_path / "stub"
    (stub / "deepspeed" / "runtime").mkdir(parents=True)
    (stub / "deepspeed" / "__init__.py").write_text(_STUB_INIT)
    (stub / "deepspeed" / "runtime" / "__init__.py").write_text("")
    (stub / "deepspeed" / "runtime" / "engine.py").write_text(_STUB_ENGINE)
    script = tmp_path / "train.py"
    script.write_text(_TRAIN)
    return stub, script


def _run_to_completion(tmp_path, stub, script, signal_at, extra_env=None):
    proc, log = _start_launcher(
        tmp_path, [str(script)], {"SIGNAL_AT": str(signal_at), **(extra_env or {})},
        pythonpath=[str(stub)],
    )
    try:
        lock = tmp_path / "job" / "lock"
        if signal_at:
            assert _wait_for(lambda: lock.exists(), timeout=60), log.read_text()
            os.remove(lock)
        assert proc.wait(timeout=120) == 0, log.read_text()
    finally:
        _stop(proc)
    return log.read_text()


@pytest.fixture
def stubbed(tmp_path):
    pytest.importorskip("torch")
    return _stub_and_script(tmp_path)


def _final(text):
    return re.findall(r"^FINAL .*$", text, re.M)[-1]


def test_deepspeed_engine_resumes_where_it_stopped(tmp_path, stubbed):
    """One rank: saved at once, mid accumulation window."""
    stub, script = stubbed
    (tmp_path / "ref").mkdir()
    (tmp_path / "run").mkdir()
    reference = _run_to_completion(tmp_path / "ref", stub, script, 0)
    text = _run_to_completion(tmp_path / "run", stub, script, 21)

    # The optimizer built inside the engine is the engine's, not FluidCR's.
    assert "TRACKED_OPTIMIZERS 0" in text
    # Saved after micro step 21, as of the last boundary: global step 10, micro 20.
    assert "DeepSpeed checkpoint now, one rank (global step 10)" in text
    assert "DeepSpeed rank 0 resuming from global step 10" in text
    assert "Resuming from epoch 1 (step 4/16)" in text
    resumed = text.split("Snapshot complete")[-1]
    assert "EPOCH 1 STEP 3" not in resumed  # batches before the boundary are skipped
    assert "EPOCH 2 STEP 0 MICRO 32" in resumed
    assert "EPOCH 0" not in resumed  # the epoch loop resumes, not restarts
    # Same weights as an uninterrupted run: micro-batch 21 was done again.
    assert _final(text) == _final(reference)
    assert _final(text).startswith("FINAL 32 64 ")

    root = tmp_path / "run" / "job" / "deepspeed"
    assert (root / "fluidcr-latest").read_text() == "fluidcr-step10"
    assert (root / "fluidcr-step10" / "fluidcr-rank0.pt").is_file()
    assert (root / "rank0" / "latest.pt.meta.json").is_file()


def test_deepspeed_engine_waits_for_the_boundary_without_immediate(tmp_path, stubbed):
    stub, script = stubbed
    (tmp_path / "ref").mkdir()
    (tmp_path / "run").mkdir()
    reference = _run_to_completion(tmp_path / "ref", stub, script, 0)
    text = _run_to_completion(tmp_path / "run", stub, script, 21,
                              {"FLUIDCR_IMMEDIATE_CHECKPOINT": "0"})
    # Saved at the boundary after micro step 21: global step 11, micro 22.
    assert "DeepSpeed checkpoint at global step 11" in text
    assert "Resuming from epoch 1 (step 6/16)" in text
    assert _final(text) == _final(reference)


def test_status_reports_deepspeed_rank_steps(tmp_path, monkeypatch, stubbed):
    from fluidcr import ctrl
    from fluidcr.distributed import write_checkpoint_meta

    job = tmp_path / "job"
    for rank, step in ((0, 40), (1, 40)):
        write_checkpoint_meta(str(job / "deepspeed" / f"rank{rank}" / "latest.pt"), step, [step], rank=rank)
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(job / "latest.pt"))
    monkeypatch.delenv("FLUIDCR_DEEPSPEED_DIR", raising=False)
    status = ctrl.status_snapshot()
    assert status["deepspeed_rank_steps"] == {"rank0": 40, "rank1": 40}
    assert status["own_global_step"] == 40
