"""Tests for the Ray integration (fluidcr.ray_integration).

The end-to-end tests stand in for Ray with a stub ``ray`` package and a driver
that forks its own "Ray worker" -- the shape a local Ray instance has under
``fluidcr-launcher``: the training process is a descendant of the driver, not
the driver itself. No Ray install and no GPU required; torch is.
"""

import os
import signal
import subprocess
import sys
import time
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import fluidcr  # noqa: E402
from fluidcr import _config, ctrl, ray_integration  # noqa: E402

LAUNCHER = "import sys; from fluidcr.launcher import main_cli; sys.exit(main_cli())"


# ---------------------------------------------------------------------------
# Builtin proxies
# ---------------------------------------------------------------------------


def test_range_and_enumerate_proxies_keep_isinstance():
    # pandas does isinstance(data, (range, RangeIndex)); a function there raises.
    assert isinstance(range(3), range)
    assert not isinstance([1], range)
    assert issubclass(range, range)
    assert isinstance(enumerate([]), enumerate)
    assert list(range(2, 5)) == [2, 3, 4]
    assert list(enumerate("ab", 1)) == [(1, "a"), (2, "b")]


# ---------------------------------------------------------------------------
# Roles, paths, registry
# ---------------------------------------------------------------------------


def test_roles(monkeypatch):
    monkeypatch.delenv(ray_integration.DRIVER_ENV, raising=False)
    assert not ray_integration.is_ray_process()
    assert not ray_integration.is_driver()

    monkeypatch.setenv(ray_integration.DRIVER_ENV, "other-host:%d" % os.getpid())
    assert ray_integration.is_ray_process()
    assert not ray_integration.is_driver()

    monkeypatch.setenv(ray_integration.DRIVER_ENV, ray_integration._self_id())
    monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))
    assert ray_integration.is_driver()
    assert not ray_integration.is_ray_process()


def test_ray_process_install_drops_handover_and_uses_rank_path(monkeypatch):
    monkeypatch.setenv(ray_integration.DRIVER_ENV, "other-host:%d" % os.getpid())
    monkeypatch.setenv(_config.SAVE_FD_ENV, "3")
    monkeypatch.setenv(_config.RESUME_FD_ENV, "4")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", "/ckpt/job/latest.pt")
    try:
        ray_integration.install()
        assert _config.SAVE_FD_ENV not in os.environ
        assert _config.RESUME_FD_ENV not in os.environ
        assert _config.checkpoint_path() == "/ckpt/job/ray/rank3/latest.pt"
    finally:
        _config.set_checkpoint_path_resolver(None)
    assert _config.checkpoint_path() == "/ckpt/job/latest.pt"


def test_register_and_poll(monkeypatch, tmp_path):
    monkeypatch.setenv(ray_integration.DRIVER_ENV, "other-host:%d" % os.getpid())
    monkeypatch.setattr(ray_integration, "_REGISTRY_DIR", str(tmp_path))
    monkeypatch.setattr(ray_integration, "_registered", False)
    # The request thread would serve the marker below inside pytest.
    monkeypatch.setattr(ray_integration, "_watch_for_request", lambda kvj: None)

    assert not ray_integration.poll_checkpoint_request()
    ray_integration.register_training_worker()
    assert (tmp_path / str(os.getpid())).exists()
    assert not ray_integration.poll_checkpoint_request()
    (tmp_path / f"{os.getpid()}.checkpoint").write_text("1")
    assert ray_integration.poll_checkpoint_request()


def test_register_is_noop_outside_ray_processes(monkeypatch, tmp_path):
    monkeypatch.delenv(ray_integration.DRIVER_ENV, raising=False)
    monkeypatch.setattr(ray_integration, "_REGISTRY_DIR", str(tmp_path))
    monkeypatch.setattr(ray_integration, "_registered", False)
    ray_integration.register_training_worker()
    assert list(tmp_path.iterdir()) == []


def test_training_workers_only_lists_descendants(monkeypatch, tmp_path):
    monkeypatch.setattr(ray_integration, "_REGISTRY_DIR", str(tmp_path))
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / str(child.pid)).write_text("x")
        (tmp_path / str(os.getppid())).write_text("x")  # alive, not below us
        (tmp_path / "999999999").write_text("x")  # gone: pruned
        assert ray_integration.training_workers() == [child.pid]
        assert not (tmp_path / "999999999").exists()
    finally:
        child.kill()
        child.wait()


def test_runtime_env_carries_fluidcr_to_workers(monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", "/ckpt/job/latest.pt")
    monkeypatch.setenv("PYTHONPATH", "/a:/b")
    bootstrap = ray_integration._bootstrap_dir()

    env = ray_integration.runtime_env_with_fluidcr(None)["env_vars"]
    assert env["PYTHONPATH"] == os.pathsep.join([bootstrap, "/a", "/b"])
    assert env["FLUIDCR_CHECKPOINT_PATH"] == "/ckpt/job/latest.pt"
    assert env[ray_integration.DRIVER_ENV] == ray_integration._self_id()

    user = {"pip": ["x"], "env_vars": {"FLUIDCR_CHECKPOINT_PATH": "/mine", "PYTHONPATH": "/u"}}
    out = ray_integration.runtime_env_with_fluidcr(user)
    assert out["pip"] == ["x"]
    assert out["env_vars"]["FLUIDCR_CHECKPOINT_PATH"] == "/mine"
    assert out["env_vars"]["PYTHONPATH"] == os.pathsep.join([bootstrap, "/u"])
    assert user["env_vars"]["PYTHONPATH"] == "/u"  # caller's dict untouched


class _FakeKV:
    """Stand-in for ray.experimental.internal_kv, shared by driver and worker."""

    def __init__(self):
        self.store = {}

    def _internal_kv_put(self, key, value, overwrite=True, namespace=None):
        self.store[(namespace, key)] = value.encode() if isinstance(value, str) else value

    def _internal_kv_get(self, key, namespace=None):
        return self.store.get((namespace, key))

    def _internal_kv_list(self, prefix, namespace=None):
        return [k.encode() for (ns, k) in self.store if ns == namespace and k.startswith(prefix)]

    def _internal_kv_del(self, key, del_by_prefix=False, namespace=None):
        for ns, k in list(self.store):
            if ns == namespace and (k.startswith(key) if del_by_prefix else k == key):
                del self.store[(ns, k)]


def test_kv_channel_reaches_workers_on_other_nodes(monkeypatch, tmp_path):
    kv = _FakeKV()
    monkeypatch.setattr(ray_integration, "_kv", lambda: (kv, "job1"))
    monkeypatch.setattr(ray_integration, "_REGISTRY_DIR", str(tmp_path))
    monkeypatch.setattr(ray_integration, "_REQUEST_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(ray_integration, "_registered", False)
    # Serve the request as the step-boundary flag: an immediate save would
    # end the pytest process (see test_single_training_process_saves_at_once).
    monkeypatch.setattr(ray_integration, "_IMMEDIATE_CHECKPOINT", False)
    monkeypatch.setenv(ray_integration.DRIVER_ENV, "head-pod:1")
    monkeypatch.setenv("RANK", "1")
    fluidcr.clear_migration_flags()
    remote = "worker-pod:77"  # a rank on another node: never visible in /proc
    kv._internal_kv_put(f"job1/worker/{remote}", "0", namespace="fluidcr")

    ray_integration.register_training_worker()
    me = ray_integration._self_id()
    pending, _ = ray_integration._kv_pending((kv, "job1"))
    assert pending == {remote, me}
    # A worker that registers after the request is not waited for.
    kv._internal_kv_put("job1/worker/retry-pod:9", "0", namespace="fluidcr")
    pending, _ = ray_integration._kv_pending((kv, "job1"), {remote, me})
    assert pending == {remote, me}

    import json

    # A request made before this worker registered does not name it.
    kv._internal_kv_put("job1/request", json.dumps({"workers": [remote]}), namespace="fluidcr")
    time.sleep(0.2)
    assert not fluidcr.checkpoint_requested()
    kv._internal_kv_put("job1/request", json.dumps({"workers": [remote, me]}), namespace="fluidcr")
    try:
        assert _wait_for(fluidcr.checkpoint_requested, 5)
    finally:
        fluidcr.clear_migration_flags()

    ray_integration.report_checkpoint_saved(42)
    kv._internal_kv_put(f"job1/saved/{remote}", '{"rank": 0, "step": 42}', namespace="fluidcr")
    pending, saved = ray_integration._kv_pending((kv, "job1"), {remote, me})
    assert pending == set()

    assert json.loads(saved[me])["step"] == 42
    ray_integration._kv_cleanup((kv, "job1"))
    assert kv.store == {}


def test_worker_finds_epoch_loop_of_a_script_it_does_not_have(monkeypatch, tmp_path):
    # Ray ships __main__ functions by value: the worker runs code whose file
    # exists only in the driver's pod.
    import linecache

    from fluidcr._ast_scan import enclosing_range_site

    script = tmp_path / "train.py"
    script.write_text(
        "def train(loader, epochs):\n"
        "    for epoch in range(epochs):\n"
        "        for step, batch in enumerate(loader):\n"
        "            pass\n"
    )
    kv = _FakeKV()
    monkeypatch.setattr(ray_integration, "_kv", lambda: (kv, "job1"))
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__file__=str(script)))
    ray_integration._publish_main_source()

    missing = str(tmp_path / "elsewhere" / "train.py")
    kv.store[("fluidcr", f"job1/source/{missing}")] = kv.store.pop(("fluidcr", f"job1/source/{script}"))
    assert enclosing_range_site(missing, 4) is None
    try:
        ray_integration._load_published_sources((kv, "job1"))
        assert enclosing_range_site(missing, 4) == (missing, 2)
    finally:
        linecache.cache.pop(missing, None)


def test_ctrl_checkpoints_a_ray_driver_without_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(ray_integration, "_REGISTRY_DIR", str(tmp_path))
    monkeypatch.setattr(ctrl, "_tree_uses_gpu", lambda pid: False)
    monkeypatch.setattr(ctrl, "_is_notebook_worker", lambda pid: False)
    monkeypatch.setattr(ctrl, "registered_worker_pids", lambda: {1: 4242})
    monkeypatch.setattr(ctrl, "_clear_refusal", lambda ppid: None)
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    sent = []
    monkeypatch.setattr(ctrl.os, "kill", lambda pid, sig: sent.append(pid))

    assert ctrl.checkpoint_ranks("all") == {4242: "skipped-no-gpu"}
    (tmp_path / "driver-4242").write_text("head:4242")
    assert ctrl.checkpoint_ranks("all") == {4242: "checkpoint-signalled"}
    assert sent == [4242]


def test_status_reports_ray_rank_steps(monkeypatch, tmp_path):
    import json

    job = tmp_path / "job"
    for rank, step in ((0, 834), (1, 830)):
        d = job / "ray" / f"rank{rank}"
        d.mkdir(parents=True)
        (d / "latest.pt.meta.json").write_text(json.dumps({"global_step": step, "saved_at": rank}))
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", str(job / "latest.pt"))
    monkeypatch.setattr(ctrl, "_own_lock_dir", lambda: str(job))
    monkeypatch.setattr(ctrl, "registered_worker_pids", lambda: {})
    snap = ctrl.status_snapshot()
    assert snap["ray_rank_steps"] == {"rank0": 834, "rank1": 830}
    assert snap["own_global_step"] == 830
    assert snap["own_checkpoint_saved_at"] == 1


def test_ctrl_counts_gpu_held_by_a_descendant(monkeypatch):
    monkeypatch.setattr(ctrl, "_pid_uses_gpu", lambda pid: False)
    monkeypatch.setattr(ctrl._gpu, "descendants", lambda pid: [pid + 1, pid + 2])
    monkeypatch.setattr(ctrl._gpu, "holds_gpu", lambda pid: pid == 12)
    assert ctrl._tree_uses_gpu(10)
    assert not ctrl._tree_uses_gpu(20)


# ---------------------------------------------------------------------------
# Step-boundary checkpoint in a single Ray process
# ---------------------------------------------------------------------------


def test_step_boundary_checkpoint_when_requested(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from fluidcr.backends import pytorch as pt

    monkeypatch.setenv(ray_integration.DRIVER_ENV, "other-host:%d" % os.getpid())
    monkeypatch.setattr(ray_integration, "_REGISTRY_DIR", str(tmp_path))
    monkeypatch.setattr(ray_integration, "_registered", True)
    fluidcr.clear_migration_flags()

    calls = []

    def fake_exit(backend=None):
        calls.append(backend)
        raise SystemExit(99)

    monkeypatch.setattr(fluidcr, "perform_checkpoint_and_exit", fake_exit)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)

    pt._maybe_coordinated_checkpoint(opt)
    assert calls == []

    # No per-step look at the marker any more: the request thread sets the flag.
    (tmp_path / f"{os.getpid()}.checkpoint").write_text("1")
    pt._maybe_coordinated_checkpoint(opt)
    assert calls == []

    fluidcr.request_checkpoint()
    try:
        with pytest.raises(SystemExit):
            pt._maybe_coordinated_checkpoint(opt)
    finally:
        fluidcr.clear_migration_flags()
    assert len(calls) == 1


def test_several_ranks_keep_the_step_boundary(monkeypatch):
    fluidcr.clear_migration_flags()
    monkeypatch.setattr(ray_integration, "_single_training_process", lambda: False)
    monkeypatch.setattr(ray_integration, "checkpoint_now", lambda: pytest.fail("saved at once"))
    try:
        ray_integration._serve_request()
        assert fluidcr.checkpoint_requested()
    finally:
        fluidcr.clear_migration_flags()


def test_immediate_checkpoint_can_be_turned_off(monkeypatch):
    fluidcr.clear_migration_flags()
    monkeypatch.setattr(ray_integration, "_IMMEDIATE_CHECKPOINT", False)
    monkeypatch.setattr(ray_integration, "checkpoint_now", lambda: pytest.fail("saved at once"))
    try:
        ray_integration._serve_request()
        assert fluidcr.checkpoint_requested()
    finally:
        fluidcr.clear_migration_flags()


# A single Ray training process: the training loop runs on a secondary thread,
# like Ray Train's training function. The request arrives through the marker
# file while the thread is somewhere the old design never looked: evaluating
# without optimizer steps, or inside a slow optimizer.step().
IMMEDIATE_WORKER = r"""
import json, os, sys, threading, time
import torch
import fluidcr
from fluidcr import ray_integration

phase = sys.argv[1]
marker = os.path.join(sys.argv[2], f"{os.getpid()}.checkpoint")

class SlowSGD(torch.optim.SGD):
    # Updates its two parameters with a pause in between: a checkpoint taken
    # inside it would see them disagree.
    def step(self, closure=None):
        a, b = self.param_groups[0]["params"]
        with torch.no_grad():
            a.add_(1.0)
            if phase == "in-step" and int(a.item()) == 3:
                open(marker, "w").write("1")
            time.sleep(0.3)
            b.add_(1.0)

a = torch.nn.Parameter(torch.zeros(1))
b = torch.nn.Parameter(torch.zeros(1))
holder = torch.nn.Module()
holder.a, holder.b = a, b
opt = SlowSGD([a, b], lr=0.1)
evals = [0]

def train():
    for _ in range(3):
        opt.step()
    print("STEPPED", opt._fluidcr_step, flush=True)
    if phase == "eval":
        open(marker, "w").write("1")
        while True:  # evaluation: no optimizer.step() ever again
            with torch.no_grad():
                holder.a * 2
            evals[0] += 1
    while True:
        opt.step()

t = threading.Thread(target=train, daemon=True)
t.start()
t.join(30)
print("NOT STOPPED", flush=True)
sys.exit(3)
"""


@pytest.mark.skipif(not hasattr(__import__("threading"), "setprofile_all_threads"),
                    reason="needs Python 3.12+")
@pytest.mark.parametrize("phase", ["eval", "in-step"])
def test_single_training_process_saves_at_once(tmp_path, phase):
    torch = pytest.importorskip("torch")
    registry = tmp_path / "registry"
    script = tmp_path / "worker.py"
    script.write_text(IMMEDIATE_WORKER)
    job = tmp_path / "ckpt" / "job"
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT
    env[ray_integration.DRIVER_ENV] = "driver-host:1"  # a Ray process, not the driver
    env["FLUIDCR_RAY_REGISTRY_DIR"] = str(registry)
    env["FLUIDCR_CHECKPOINT_PATH"] = str(job / "latest.pt")
    env.pop("RANK", None)

    start = time.time()
    out = subprocess.run(
        [sys.executable, "-u", str(script), phase, str(registry)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
    )
    elapsed = time.time() - start
    assert out.returncode == 99, out.stdout
    assert "NOT STOPPED" not in out.stdout
    saved = torch.load(job / "ray" / "rank0" / "latest.pt", weights_only=False)
    a, b = (v.item() for v in saved["models"][0]["state_dict"].values())
    steps = saved["step_counts"][0]
    # Never half a step: both parameters moved once per counted step.
    assert a == b == steps, (a, b, steps, out.stdout)
    assert steps == 3, out.stdout
    assert elapsed < 20, elapsed


# ---------------------------------------------------------------------------
# Driver: SIGUSR1 is kept from Ray Tune
# ---------------------------------------------------------------------------


GUARD_SCRIPT = r"""
import os, signal, sys, types
sys.modules["ray"] = types.ModuleType("ray")
import fluidcr
from fluidcr import ray_integration
os.environ["FLUIDCR_RAY_DRIVER"] = ray_integration._self_id()
ray_integration._keep_sigusr1_handler()
signal.signal(signal.SIGUSR1, lambda *a: None)  # what Ray Tune does
assert signal.getsignal(signal.SIGUSR1) is fluidcr._sigusr1_handler
other = lambda *a: None
signal.signal(signal.SIGUSR2, other)
assert signal.getsignal(signal.SIGUSR2) is other
print("ok")
"""


def test_driver_keeps_sigusr1_handler():
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    out = subprocess.run(
        [sys.executable, "-c", GUARD_SCRIPT], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")


# ---------------------------------------------------------------------------
# End to end under the real Launcher
# ---------------------------------------------------------------------------

# Driver: imports the stub ray, forks the training process, and blocks like
# Trainer.fit(). A checkpoint makes the worker exit with 99, which the stub
# reports as a failure -- the driver must still exit with 99.
DRIVER = r"""
import subprocess, sys, time
import ray  # stub: makes this process the Ray driver
proc = subprocess.Popen([sys.executable, "-u", sys.argv[1]])
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Ray worker died with {rc}")
"""

# "Ray worker": a training loop with no FluidCR code.
WORKER = r"""
import os, time
import torch
torch.manual_seed(0)
model = torch.nn.Linear(4, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
start = getattr(opt, "_fluidcr_step", 0)
print(f"WORKER pid={os.getpid()} start={start}", flush=True)
for step in range(10000):
    loss = model(torch.ones(1, 4)).sum()
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"STEP {opt._fluidcr_step}", flush=True)
    time.sleep(0.05)
"""


def _wait_for(predicate, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_driver_round_end_to_end(tmp_path):
    pytest.importorskip("torch")
    stub = tmp_path / "stub"
    (stub / "ray").mkdir(parents=True)
    (stub / "ray" / "__init__.py").write_text("")
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER)
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER)

    ckpt_dir = tmp_path / "ckpt"
    job_dir = ckpt_dir / "job"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([REPO_ROOT, str(stub)])
    env["FLUIDCR_CHECKPOINT_DIR"] = str(ckpt_dir)
    env["FLUIDCR_CHECKPOINT_PATH"] = str(job_dir / "latest.pt")
    env["FLUIDCR_REGISTRY_DIR"] = str(tmp_path / "registry")
    env["FLUIDCR_RAY_REGISTRY_DIR"] = str(tmp_path / "ray-registry")
    env.pop(ray_integration.DRIVER_ENV, None)

    log = open(tmp_path / "launcher.log", "w+")
    launcher = subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, "--debug", sys.executable, "-u", str(driver), str(worker)],
        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )

    def text():
        log.flush()
        return (tmp_path / "launcher.log").read_text()

    try:
        assert _wait_for(lambda: "STEP 20" in text()), text()
        registry = tmp_path / "registry"
        driver_pid = int((registry / str(launcher.pid)).read_text())
        os.kill(driver_pid, signal.SIGUSR1)

        assert _wait_for(lambda: (job_dir / "lock").exists()), text()
        out = text()
        assert "Worker exited with code 99" in out
        saved = job_dir / "ray" / "rank0" / "latest.pt"
        assert saved.exists(), out
        import json

        step = json.loads((job_dir / "ray" / "rank0" / "latest.pt.meta.json").read_text())["global_step"]
        assert step >= 20

        # Nothing but the Launcher is left: the driver's tree is gone and reaped.
        from fluidcr import _gpu

        assert _wait_for(lambda: _gpu.descendants(launcher.pid) == [], 10), _gpu.descendants(launcher.pid)

        os.remove(job_dir / "lock")
        assert _wait_for(lambda: f"start={step}" in text()), text()
        assert _wait_for(lambda: f"STEP {step + 5}" in text()), text()
    finally:
        os.killpg(launcher.pid, signal.SIGKILL)
        launcher.wait()
        log.close()
