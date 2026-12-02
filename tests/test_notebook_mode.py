"""Notebook mode: a Jupyter kernel run as the Worker.

The kernel saves its whole user namespace on SIGUSR1 and exits; the respawned
kernel loads it back and resumes the interrupted cell. These tests drive the
save/restore path with a stand-in for the IPython shell, through the same
memfd handover the Launcher uses.
"""

import os
import signal
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")


def _import_dynamo_with_real_range():
    # Newer torch evaluates ``slice | range`` when torch._dynamo is first
    # imported, which optimizer.step() does lazily; that fails once FluidCR
    # has replaced builtins.range with its proxy function.
    import builtins

    patched = builtins.range
    builtins.range = getattr(sys.modules.get("fluidcr"), "_original_range", patched)
    try:
        import torch._dynamo  # noqa: F401
    except Exception:
        pass
    finally:
        builtins.range = patched


_import_dynamo_with_real_range()

import fluidcr  # noqa: E402
from fluidcr import _ast_scan, launcher, notebook  # noqa: E402
from fluidcr._config import RESUME_FD_ENV, SAVE_FD_ENV  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402

pt._apply_patches(None)


class Events:
    def __init__(self):
        self.callbacks = {}

    def register(self, event, fn):
        self.callbacks.setdefault(event, []).append(fn)

    def trigger(self, event, *args):
        for fn in self.callbacks.get(event, []):
            fn(*args)


class Compiler:
    def __init__(self, pid):
        self.pid = pid

    def get_code_name(self, raw_code, code, number):
        return f"/tmp/ipykernel_{self.pid}/{abs(hash(raw_code))}.py"


class Shell:
    def __init__(self, pid=100):
        self.user_ns = {"In": [], "Out": {}, "_i1": "a = 1", "_": None, "__name__": "__main__"}
        self.user_ns_hidden = {"In": [], "Out": {}}
        self.events = Events()
        self.execution_count = 1
        self.compile = Compiler(pid)

    def run(self, cell, body=None):
        info = types.SimpleNamespace(raw_cell=cell)
        self.events.trigger("pre_run_cell", info)
        if body is not None:
            body()
        self.events.trigger("post_run_cell", types.SimpleNamespace(info=info))


@pytest.fixture
def handover(monkeypatch):
    """One memfd shared by the dying kernel (save) and the respawned one (resume)."""
    fd = launcher._memfd_create("fluidcr-test")
    monkeypatch.setenv(SAVE_FD_ENV, str(fd))
    monkeypatch.delenv(RESUME_FD_ENV, raising=False)
    monkeypatch.setattr(notebook, "RERUN", False)
    previous = signal.getsignal(signal.SIGUSR1)
    saved = {k: getattr(pt, k) for k in (
        "_steps_per_epoch", "_epoch_site", "_saved_epoch", "_dataloader_skip",
        "_epoch_range_patch_consumed", "_checkpoint_loaded", "_scope_start",
        "_pending_checkpoint",
    )}
    yield fd
    signal.signal(signal.SIGUSR1, previous)
    for k, v in saved.items():
        setattr(pt, k, v)
    for k, v in (("_shell", None), ("_kernel", None), ("_running_cell", None),
                 ("_rerun", None), ("_notice", None)):
        setattr(notebook, k, v)
    notebook._cell_base.clear()
    notebook._restored_names.clear()
    try:
        os.close(fd)
    except OSError:
        pass


def _respawn(monkeypatch, fd):
    monkeypatch.delenv(SAVE_FD_ENV, raising=False)
    monkeypatch.setenv(RESUME_FD_ENV, str(os.dup(fd)))
    for k in ("_shell", "_running_cell", "_rerun", "_notice"):
        setattr(notebook, k, None)
    notebook._cell_base.clear()
    notebook._restored_names.clear()


def _gen():
    yield 1


def test_not_attached_by_default():
    assert not notebook.attached()


def test_install_is_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(notebook, "ENABLED", False)
    before = list(sys.meta_path)
    notebook.install()
    assert sys.meta_path == before


def test_namespace_round_trip(monkeypatch, handover):
    shell = Shell()
    notebook.attach(shell)
    assert signal.getsignal(signal.SIGUSR1) is fluidcr._sigusr1_handler

    model = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters())
    for _ in range(3):
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
    shell.user_ns.update(a=1, cfg={"lr": 0.1}, model=model, opt=opt, os=os, it=_gen())

    skipped = notebook.save()
    assert set(skipped) == {"it"}

    _respawn(monkeypatch, handover)
    new = Shell(pid=200)
    notebook.attach(new)
    ns = new.user_ns
    assert ns["a"] == 1 and ns["cfg"] == {"lr": 0.1} and ns["os"] is os
    assert "it" not in ns and "In" not in notebook.last_restore["restored"]
    assert torch.equal(ns["model"].weight, model.weight)
    # One pickle: the optimizer still updates the restored model's parameters.
    assert ns["opt"].param_groups[0]["params"][0] is ns["model"].weight
    assert ns["opt"]._fluidcr_step == 3
    ns["model"](torch.randn(8, 4)).sum().backward()
    ns["opt"].step()
    assert ns["opt"]._fluidcr_step == 4
    assert ("These variables could not be saved at checkpoint: it (generator). "
            "To get them back, run the cells that create them again.") in notebook._notice


def test_interrupted_cell_resumes_at_saved_step(monkeypatch, handover):
    shell = Shell()
    notebook.attach(shell)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    shell.user_ns.update(model=model, opt=opt)

    # An earlier cell already trained 7 steps with the same optimizer.
    def earlier():
        for _ in range(7):
            opt.step()
    shell.run("warmup()", earlier)

    cell = "for epoch in range(3):\n    for b in loader:\n        opt.step()\n"
    shell.events.trigger("pre_run_cell", types.SimpleNamespace(raw_cell=cell))
    pt._steps_per_epoch = 4
    pt._epoch_site = ("/tmp/ipykernel_100/cell.py", 1)
    for _ in range(6):  # epoch 1, one batch in
        opt.step()
    notebook.save()

    _respawn(monkeypatch, handover)
    new = Shell(pid=200)
    notebook.attach(new)
    pt._saved_epoch = 0
    pt._dataloader_skip = 0
    info = types.SimpleNamespace(raw_cell=cell)
    new.events.trigger("pre_run_cell", info)
    assert (pt._saved_epoch, pt._dataloader_skip, pt._steps_per_epoch) == (1, 2, 4)
    assert pt._epoch_site[0].startswith("/tmp/ipykernel_200/")

    # A second checkpoint during the re-run counts from the cell's start.
    new_opt = new.user_ns["opt"]
    assert new_opt._fluidcr_step == 13
    new_opt.step()
    assert notebook._cell_progress(pt)["cell_steps"] == 7

    new.events.trigger("post_run_cell", types.SimpleNamespace(info=info))
    assert notebook._rerun is None and pt._dataloader_skip == 0 and pt._saved_epoch == 0


def test_manual_rerun_shows_notice_in_the_resumed_cell(monkeypatch, handover, capsys):
    shell = Shell()
    notebook.attach(shell)
    opt = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1)
    shell.user_ns.update(opt=opt, it=_gen())
    cell = "# train\nmain()\n"
    shell.events.trigger("pre_run_cell", types.SimpleNamespace(raw_cell=cell))
    opt.step()
    notebook.save()

    _respawn(monkeypatch, handover)
    new = Shell(pid=204)
    notebook.attach(new)
    capsys.readouterr()
    new.events.trigger("pre_run_cell", types.SimpleNamespace(raw_cell=cell))
    out = capsys.readouterr().out
    assert "Notebook restored" in out and "it" in out
    assert "A cell was paused by the checkpoint (first line: '# train'). Run it again without editing it" in out
    assert pt._dataloader_skip == 1


def test_other_cells_do_not_inherit_resume_state(monkeypatch, handover):
    shell = Shell()
    notebook.attach(shell)
    opt = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1)
    shell.user_ns["opt"] = opt
    cell = "train()"
    shell.events.trigger("pre_run_cell", types.SimpleNamespace(raw_cell=cell))
    for _ in range(3):
        opt.step()
    notebook.save()

    _respawn(monkeypatch, handover)
    new = Shell(pid=201)
    notebook.attach(new)
    new.run("print(1)")
    assert pt._dataloader_skip == 0
    new.events.trigger("pre_run_cell", types.SimpleNamespace(raw_cell=cell))
    assert pt._dataloader_skip == 3


def test_idle_snapshot_has_no_cell_to_rerun(monkeypatch, handover):
    shell = Shell()
    notebook.attach(shell)
    shell.user_ns["x"] = torch.arange(5)
    notebook.save()

    _respawn(monkeypatch, handover)
    new = Shell(pid=202)
    notebook.attach(new)
    assert torch.equal(new.user_ns["x"], torch.arange(5))
    assert notebook._rerun is None


def test_epoch_site_found_in_cell_source(monkeypatch):
    import linecache

    name = "/tmp/ipykernel_999/no_such_cell.py"
    src = "for epoch in range(3):\n    for b in loader:\n        pass\n"
    monkeypatch.setitem(linecache.cache, name, (len(src), None, src.splitlines(True), name))
    _ast_scan._range_loop_cache.pop(name, None)
    assert _ast_scan.enclosing_range_site(name, 3) == (name, 1)


def test_models_local_to_the_cell_come_back_on_rerun(monkeypatch, handover):
    """The user's notebook: model and optimizer live inside main()."""
    shell = Shell()
    notebook.attach(shell)
    # Left over from an earlier cell: must not shift the position matching.
    shell.run("old = torch.optim.SGD(torch.nn.Linear(3, 3).parameters(), lr=1)",
              lambda: shell.user_ns.update(old=torch.optim.SGD(torch.nn.Linear(3, 3).parameters(), lr=1)))

    cell = "main()"
    built = {}

    def main(steps):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.1)
        built["model"], built["opt"] = model, opt
        for _ in range(steps):
            model(torch.randn(8, 4)).sum().backward()
            opt.step()
            opt.zero_grad()

    shell.events.trigger("pre_run_cell", types.SimpleNamespace(raw_cell=cell))
    main(5)
    saved_weight = built["model"].weight.detach().clone()
    notebook.save()

    _respawn(monkeypatch, handover)
    new = Shell(pid=203)
    notebook.attach(new)
    info = types.SimpleNamespace(raw_cell=cell)
    new.events.trigger("pre_run_cell", info)
    assert pt._dataloader_skip == 5
    main(0)  # the re-run builds fresh objects; the saved state lands in them
    assert torch.equal(built["model"].weight, saved_weight)
    assert built["opt"]._fluidcr_step == 5
    assert built["opt"].state[built["model"].weight]["step"].item() == 5
    new.events.trigger("post_run_cell", types.SimpleNamespace(info=info))
    assert pt._pending_checkpoint is None and pt._checkpoint_loaded


def test_second_generation_keeps_restored_variables(monkeypatch, handover):
    """IPython hides whatever is in user_ns when it finishes initializing."""
    shell = Shell()
    notebook.attach(shell)
    shell.user_ns.update(a=1, w=torch.ones(2))
    notebook.save()

    _respawn(monkeypatch, handover)
    gen1 = Shell(pid=300)
    notebook.attach(gen1)
    gen1.user_ns_hidden.update(gen1.user_ns)  # what init_code() does
    gen1.user_ns["c"] = 3
    # The Launcher hands every spawn a fresh descriptor to save into.
    fd2 = launcher._memfd_create("fluidcr-test-gen1")
    monkeypatch.setenv(SAVE_FD_ENV, str(fd2))
    notebook.save()

    _respawn(monkeypatch, fd2)
    gen2 = Shell(pid=301)
    notebook.attach(gen2)
    assert gen2.user_ns["a"] == 1 and gen2.user_ns["c"] == 3
    assert torch.equal(gen2.user_ns["w"], torch.ones(2))


# ---------------------------------------------------------------------------
# Declining a checkpoint: the kernel keeps running whenever exiting would lose
# the session or the container would not restore.
# ---------------------------------------------------------------------------


@pytest.fixture
def lock_dir(monkeypatch, tmp_path):
    """The Launcher's per-instance directory, where the refusal note goes."""
    directory = tmp_path / "58"
    monkeypatch.setattr(notebook, "CHECKPOINT_PATH", str(directory / "latest.pt"))
    monkeypatch.setattr(notebook._gpu, "gpu_holders", lambda exclude=(), table=None: [])
    exits = []
    monkeypatch.setattr(notebook.os, "_exit", exits.append)
    cancelled = []
    monkeypatch.setattr(fluidcr, "cancel_checkpoint_watchdog", lambda: cancelled.append(True))
    return types.SimpleNamespace(path=directory, exits=exits, cancelled=cancelled)


def _refusal(lock_dir):
    import json

    return json.loads((lock_dir.path / "refused").read_text())["reason"]


def test_checkpoint_saves_and_exits_when_safe(handover, lock_dir):
    shell = Shell()
    notebook.attach(shell)
    shell.user_ns.update(a=1, w=torch.ones(4))

    notebook.checkpoint_and_exit()

    assert lock_dir.exits == [notebook.EXIT_CODE]
    assert lock_dir.cancelled == [True]
    assert os.fstat(handover).st_size > 0
    assert not (lock_dir.path / "refused").exists()


def test_checkpoint_declined_while_another_process_holds_the_gpu(monkeypatch, handover, lock_dir):
    shell = Shell()
    notebook.attach(shell)
    shell.user_ns["a"] = 1
    monkeypatch.setattr(notebook._gpu, "gpu_holders",
                        lambda exclude=(), table=None: [(4242, "python train.py")])

    notebook.checkpoint_and_exit()

    assert lock_dir.exits == []
    assert "PID 4242 (python train.py)" in _refusal(lock_dir)
    assert os.fstat(handover).st_size == 0


def test_checkpoint_declined_when_the_snapshot_would_not_fit(monkeypatch, handover, lock_dir):
    shell = Shell()
    notebook.attach(shell)
    shell.user_ns["big"] = torch.zeros(1 << 20)
    monkeypatch.setattr(notebook, "_memory_headroom", lambda: 64 * 1024 * 1024)

    notebook.checkpoint_and_exit()

    assert lock_dir.exits == []
    assert "memory limit" in _refusal(lock_dir)
    assert os.fstat(handover).st_size == 0
    assert notebook.attached()


def test_write_stops_and_discards_when_memory_runs_out(monkeypatch, handover, lock_dir):
    shell = Shell()
    notebook.attach(shell)
    shell.user_ns["big"] = torch.zeros(1 << 20)
    readings = iter([10 ** 12])  # the up-front estimate passes, the write guard does not
    monkeypatch.setattr(notebook, "_memory_headroom", lambda: next(readings, 0))

    notebook.checkpoint_and_exit()

    assert lock_dir.exits == []
    assert "ran short of memory" in _refusal(lock_dir)
    assert os.fstat(handover).st_size == 0


def test_a_new_checkpoint_clears_the_previous_refusal(monkeypatch, handover, lock_dir):
    shell = Shell()
    notebook.attach(shell)
    lock_dir.path.mkdir()
    (lock_dir.path / "refused").write_text('{"reason": "old"}')

    notebook.checkpoint_and_exit()

    assert lock_dir.exits == [notebook.EXIT_CODE]
    assert not (lock_dir.path / "refused").exists()


def test_stop_children_reaches_grandchildren(monkeypatch):
    import subprocess
    import time

    root = subprocess.Popen(["bash", "-c", "sleep 300 & sleep 300; wait"])
    try:
        for _ in range(100):
            if len(notebook._gpu.descendants(root.pid)) >= 2:
                break
            time.sleep(0.02)
        grandchildren = notebook._gpu.descendants(root.pid)
        assert len(grandchildren) >= 2
        monkeypatch.setattr(notebook.os, "getpid", lambda: root.pid)
        notebook._stop_children()
        monkeypatch.undo()
        assert [p for p in grandchildren if not notebook._is_zombie(p)] == []
    finally:
        root.kill()
        root.wait()


def test_bulk_sizes_counts_a_shared_storage_once():
    np = pytest.importorskip("numpy")
    t = torch.zeros(1024)
    sizes = notebook._bulk_sizes({"t": t, "view": t[:10], "arr": np.zeros(100), "raw": b"xyz"})
    assert sizes == (803, 4096, 0)


def test_probe_leaves_tensor_data_out():
    big = torch.zeros(1 << 20)
    ok, failed = notebook._picklable({"big": big, "g": _gen()}, notebook._pickle_module())
    assert set(ok) == {"big"} and set(failed) == {"g"}

    class Count(notebook._NullSink):
        n = 0

        def write(self, data):
            Count.n += len(data)
            return len(data)

    notebook._probe_pickler(notebook._pickle_module())(Count(), protocol=5).dump(big)
    assert Count.n < 4096


# The child only closes descriptors and exits, so torch's threads cannot deadlock it.
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_forked_child_drops_the_snapshot_descriptors(monkeypatch):
    """EG forks its server_listener before the kernel loads the snapshot."""
    resume = launcher._memfd_create("fluidcr-test-resume")
    save = launcher._memfd_create("fluidcr-test-save")
    monkeypatch.setenv(RESUME_FD_ENV, str(resume))
    monkeypatch.setenv(SAVE_FD_ENV, str(save))
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        notebook._drop_handover_in_child()
        closed = all(_closed(fd) for fd in (resume, save))
        gone = RESUME_FD_ENV not in os.environ and SAVE_FD_ENV not in os.environ
        os.write(write, b"1" if closed and gone else b"0")
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(read, 1) == b"1"
    os.fstat(resume)  # the parent keeps its own
    for fd in (resume, save, read, write):
        os.close(fd)


def _closed(fd):
    try:
        os.fstat(fd)
    except OSError:
        return True
    return False
