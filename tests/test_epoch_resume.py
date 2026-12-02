"""Epoch resume without code changes in the training script.

After a checkpoint the worker re-runs the script from the top. The model, optimizer and RNG come back
from the checkpoint; these tests cover the part that used to restart: the epoch counter and the batches
already done inside the current epoch, for training loops of any shape.

No torch and no GPU: the DataLoader is a stand-in with the same iteration protocol.
"""

import os
import pickle
import sys
import types
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fluidcr  # noqa: E402,F401  (patches builtins.range / enumerate / iter, as in a real run)
from fluidcr import _ast_scan  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


class FakeLoader:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(range(self.n))


class StreamLoader:
    def __iter__(self):
        return iter(range(5))


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(pt, "_steps_per_epoch", None)
    monkeypatch.setattr(pt, "_saved_epoch", 0)
    monkeypatch.setattr(pt, "_dataloader_skip", 0)
    monkeypatch.setattr(pt, "_epoch_site", None)
    monkeypatch.setattr(pt, "_epoch_range_patch_consumed", False)
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_batches_consumed", 0)
    monkeypatch.setattr(pt, "_batches_at_last_update", None)
    monkeypatch.setattr(pt, "_outer_counting", False)
    monkeypatch.setattr(pt, "_cached_checkpoint", None)
    monkeypatch.setattr(FakeLoader, "__iter__", FakeLoader.__iter__)
    monkeypatch.setattr(StreamLoader, "__iter__", StreamLoader.__iter__)
    pt._install_dataloader_patch(FakeLoader)
    pt._install_dataloader_patch(StreamLoader)
    yield


def write_script(tmp_path, source, name="train.py"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return path


def run(path, **names):
    namespace = {"FakeLoader": FakeLoader, "StreamLoader": StreamLoader, "seen": [], **names}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["seen"]


def restore_as_a_new_process(site, epoch, step_in_epoch, steps_per_epoch):
    """What _try_load_checkpoint leaves behind in a fresh worker."""
    pt._epoch_site = tuple(site) if site else None
    pt._saved_epoch = epoch
    pt._steps_per_epoch = steps_per_epoch
    pt._dataloader_skip = step_in_epoch
    pt._epoch_range_patch_consumed = False


SHAPES = {
    "plain_for_range_n": ("""
loader = FakeLoader(6)
for epoch in range(4):
    for batch in loader:
        seen.append((epoch, batch))
""", [(e, b) for e in range(4) for b in range(6)]),
    "plain_for_one_based": ("""
loader = FakeLoader(6)
for epoch in range(1, 5):
    for batch in loader:
        seen.append((epoch, batch))
""", [(e, b) for e in range(1, 5) for b in range(6)]),
    "enumerate": ("""
loader = FakeLoader(6)
for epoch in range(4):
    for step, batch in enumerate(loader):
        seen.append((epoch, batch))
""", [(e, b) for e in range(4) for b in range(6)]),
    "range_with_start_and_stop": ("""
loader = FakeLoader(6)
start = 10
for epoch in range(start, start + 4):
    for batch in loader:
        seen.append((epoch, batch))
""", [(e, b) for e in range(10, 14) for b in range(6)]),
    "helper_function": ("""
loader = FakeLoader(6)

def train_one_epoch(epoch):
    for batch in loader:
        seen.append((epoch, batch))

for epoch in range(4):
    train_one_epoch(epoch)
""", [(e, b) for e in range(4) for b in range(6)]),
    "validation_loop_after_training": ("""
loader = FakeLoader(6)
val = FakeLoader(2)
for epoch in range(4):
    for batch in loader:
        seen.append((epoch, batch))
    for batch in val:
        pass
""", [(e, b) for e in range(4) for b in range(6)]),
}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_restored_run_continues_at_the_saved_epoch_and_batch(tmp_path, shape):
    source, full = SHAPES[shape]
    path = write_script(tmp_path, source)

    first = run(path)
    assert first == full
    assert pt._steps_per_epoch == 6, "learned from the DataLoader, nothing declared"
    assert pt._epoch_site is not None, "the epoch loop was found while training"
    site = pt._epoch_site

    # checkpointed in the third epoch, after three batches (global step 15 with 6 batches per epoch)
    saved_epoch, saved_step = 15 // 6, 15 % 6
    restore_as_a_new_process(site, saved_epoch, saved_step, 6)
    second = run(path)

    done = saved_epoch * 6 + saved_step
    assert second == full[done:], shape


def test_the_second_checkpoint_after_a_resume_still_knows_the_epoch(tmp_path):
    source, full = SHAPES["plain_for_range_n"]
    path = write_script(tmp_path, source)
    run(path)
    restore_as_a_new_process(pt._epoch_site, 1, 2, 6)
    run(path)
    assert pt._epoch_site is not None and pt._steps_per_epoch == 6


def test_only_the_recorded_loop_is_resumed(tmp_path):
    """A range() of another loop, even with the same size, is left alone."""
    path = write_script(tmp_path, """
loader = FakeLoader(6)
before = list(range(4))
for epoch in range(4):
    for batch in loader:
        seen.append((epoch, batch))
after = list(range(4))
""")
    run(path)
    site = pt._epoch_site
    restore_as_a_new_process(site, 2, 0, 6)
    namespace = {"FakeLoader": FakeLoader, "seen": []}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    assert namespace["before"] == [0, 1, 2, 3]
    assert namespace["after"] == [0, 1, 2, 3]
    assert namespace["seen"][0] == (2, 0)


def test_a_loop_changed_after_the_checkpoint_is_not_patched_by_accident(tmp_path):
    path = write_script(tmp_path, SHAPES["plain_for_range_n"][0])
    run(path)
    site = pt._epoch_site
    other = write_script(tmp_path, "seen = []\nfor epoch in range(4):\n    seen.append(epoch)\n", "other.py")
    restore_as_a_new_process(site, 2, 0, 6)
    assert run(other) == [0, 1, 2, 3]


def test_a_saved_epoch_beyond_the_new_range_leaves_the_loop_alone(tmp_path):
    path = write_script(tmp_path, SHAPES["plain_for_range_n"][0])
    run(path)
    restore_as_a_new_process(pt._epoch_site, 9, 0, 6)
    assert [e for e, _ in run(path)][0] == 0


def test_a_fresh_run_is_never_patched(tmp_path):
    path = write_script(tmp_path, SHAPES["plain_for_one_based"][0])
    assert run(path) == SHAPES["plain_for_one_based"][1]
    assert run(path) == SHAPES["plain_for_one_based"][1]


def test_the_batch_skip_applies_to_the_training_loader_only(tmp_path):
    pt._steps_per_epoch = 6
    pt._dataloader_skip = 3
    assert list(FakeLoader(2)) == [0, 1], "a loader of another length is not the training loader"
    assert pt._dataloader_skip == 3
    assert list(FakeLoader(6)) == [3, 4, 5]
    assert pt._dataloader_skip == 0
    assert list(FakeLoader(6)) == [0, 1, 2, 3, 4, 5]


def test_a_loader_without_a_length_is_skipped_when_the_epoch_length_is_unknown():
    pt._dataloader_skip = 2
    assert list(StreamLoader()) == [2, 3, 4]


def test_enumerate_over_a_real_dataloader_and_the_loader_patch_do_not_skip_twice():
    # enumerate() skips by itself for torch's DataLoader; the loader patch must then stay out of it
    torch_like = type("DataLoader", (FakeLoader,), {"__module__": "torch.utils.data.dataloader"})
    pt._steps_per_epoch = 6
    pt._dataloader_skip = 2
    assert list(enumerate(torch_like(6))) == [(2, 2), (3, 3), (4, 4), (5, 5)]
    assert pt._dataloader_skip == 0


def test_enclosing_range_site_finds_the_innermost_range_loop(tmp_path):
    path = write_script(tmp_path, """
def f(loader):
    for run in range(2):
        for epoch in range(1, 5):
            for batch in loader:
                pass
    for x in loader:
        pass
""")
    inner = _ast_scan.enclosing_range_site(str(path), 5)
    assert inner == (str(path.resolve()), 4)
    assert _ast_scan.enclosing_range_site(str(path), 7) is None
    assert _ast_scan.enclosing_range_site("<stdin>", 5) is None
    assert _ast_scan.enclosing_range_site(str(tmp_path / "missing.py"), 5) is None


def test_the_checkpoint_carries_the_epoch_site_and_a_restore_reads_it(tmp_path, monkeypatch):
    class Optimizer:
        _fluidcr_step = 15

        def state_dict(self):
            return {}

        def load_state_dict(self, state):
            """A restore that cannot put the optimizer back now stops the run."""

    optimizer = Optimizer()
    saved = {}

    def fake_save(payload, target):
        saved["payload"] = payload
        with open(target, "wb") as handle:
            pickle.dump(payload, handle)

    fake_torch = types.ModuleType("torch")
    fake_torch.save = fake_save
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(pt, "_tracked_optimizers", [weakref.ref(optimizer)])
    monkeypatch.setattr(pt, "_collect_rng_states", lambda: {})
    monkeypatch.setattr(pt, "inherited_fd", lambda name: None)
    pt._steps_per_epoch = 6
    pt._epoch_site = ("/work/train.py", 12)

    pt._save_checkpoint(str(tmp_path / "ckpt" / "latest.pt"))
    payload = saved["payload"]
    assert (payload["epoch"], payload["step_in_epoch"], payload["steps_per_epoch"]) == (2, 3, 6)
    assert payload["epoch_site"] == ["/work/train.py", 12]

    pt._steps_per_epoch = None
    pt._epoch_site = None
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(pt, "_read_checkpoint", lambda: payload)
    monkeypatch.setattr(pt, "release_checkpoint_handover", lambda: None)
    pt._try_load_checkpoint()
    assert (pt._saved_epoch, pt._steps_per_epoch, pt._dataloader_skip) == (2, 6, 3)
    assert pt._epoch_site == ("/work/train.py", 12)


def test_an_old_checkpoint_without_a_site_keeps_the_previous_behaviour(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(pt, "_read_checkpoint", lambda: {
        "models": [], "optimizers": [], "step_counts": [15], "epoch": 2, "step_in_epoch": 3, "steps_per_epoch": 6})
    monkeypatch.setattr(pt, "release_checkpoint_handover", lambda: None)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    pt._try_load_checkpoint()
    assert pt._epoch_site is None and pt._saved_epoch == 2
    path = write_script(tmp_path, SHAPES["plain_for_range_n"][0])
    # no site recorded: only the old enumerate-in-the-loop pattern is patched, a plain for is not
    assert [e for e, _ in run(path)][0] == 0


def test_a_restore_into_a_new_pod_resumes_a_configmap_mounted_script(tmp_path):
    """The script path is a ConfigMap symlink whose target directory is renamed per pod.

    kubelet mounts /workspace/train.py -> ..data/train.py -> ..<timestamp>/train.py, and the
    timestamped directory differs in every pod. A worker restored into a new pod must still
    find the recorded epoch loop; otherwise it skips the saved batches but restarts at epoch 0.
    """
    source, full = SHAPES["enumerate"]

    def mount_configmap(stamp):
        workspace = tmp_path / "workspace"
        workspace.mkdir(exist_ok=True)
        for old in workspace.iterdir():
            if old.is_symlink() or old.is_file():
                old.unlink()
        real = workspace / stamp
        real.mkdir()
        (real / "train.py").write_text(source, encoding="utf-8")
        (workspace / "..data").symlink_to(stamp)
        (workspace / "train.py").symlink_to("..data/train.py")
        return workspace / "train.py"

    path = mount_configmap("..2026_11_06_03_00_00.111")
    run(path)
    site = pt._epoch_site
    assert site is not None and site[2] == str(path)

    # The checkpoint travels to a new pod: same script path, different target directory.
    path = mount_configmap("..2026_11_06_03_10_00.222")
    restore_as_a_new_process(site, 2, 3, 6)
    resumed = run(path)
    assert resumed == full[2 * 6 + 3:]


def test_a_two_element_site_from_an_older_checkpoint_still_matches_by_resolved_path(tmp_path):
    source, full = SHAPES["plain_for_range_n"]
    path = write_script(tmp_path, source)
    run(path)
    restore_as_a_new_process(pt._epoch_site[:2], 1, 2, 6)
    assert run(path) == full[1 * 6 + 2:]


def test_saved_epoch_site_dropped_when_the_script_moved(tmp_path):
    """A checkpoint saved before the script was edited names a line that is no
    longer the epoch loop; keeping it would restart the epoch counter at 0 on
    every later resume."""
    from fluidcr.backends.pytorch import _site_is_range_loop

    script = tmp_path / "train.py"
    script.write_text(
        "import os\n"
        "for epoch in range(5):\n"
        "    for step, b in enumerate([1, 2]):\n"
        "        pass\n"
    )
    assert _site_is_range_loop((str(script), 2, str(script)))
    assert not _site_is_range_loop((str(script), 1, str(script)))
    # No source to look at: keep the site.
    missing = str(tmp_path / "gone.py")
    assert _site_is_range_loop((missing, 1, missing))
