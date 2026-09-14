"""Test the checkpoint metadata sidecar written next to every saved ``.pt``.

The sidecar exists so that a process which cannot ``torch.load`` a checkpoint --
an operator, a shell, this test -- can still tell which training step the file
holds. Because the per-rank directories live on the shared PVC, one reader sees
the step of every rank in the world, which is what makes a cross-rank consistency
check possible before a restore resumes the job.

No torch and no GPU required.

    pytest tests/test_checkpoint_meta.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import distributed  # noqa: E402


def _rank_ckpt(tmp_path, rank: int) -> str:
    rank_dir = tmp_path / f"rank{rank}"
    rank_dir.mkdir(exist_ok=True)
    return str(rank_dir / "latest.pt")


def _use_pvc(tmp_path, monkeypatch, rank: int = 1) -> str:
    """Lay out a throwaway PVC root exactly like the DDP example."""
    path = _rank_ckpt(tmp_path, rank)
    monkeypatch.delenv("FLUIDCR_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_PATH", path)
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "3")
    return path


def test_sidecar_sits_next_to_the_checkpoint(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch)

    written = distributed.write_checkpoint_meta(path, 1400, [1400])

    assert written == path + ".meta.json"
    assert written == distributed.meta_path(path)
    assert os.path.isfile(written)


def test_sidecar_records_step_rank_and_world(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch, rank=2)

    distributed.write_checkpoint_meta(path, 14270, [14270])
    meta = distributed.read_checkpoint_meta(path)

    assert meta["global_step"] == 14270
    assert meta["step_counts"] == [14270]
    assert meta["rank"] == 2
    assert meta["world_size"] == 3
    assert meta["saved_at"] > 0


def test_explicit_rank_beats_the_environment(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch, rank=1)

    distributed.write_checkpoint_meta(path, 5, [5], rank=7, world_size=9)
    meta = distributed.read_checkpoint_meta(path)

    assert meta["rank"] == 7
    assert meta["world_size"] == 9


def test_sidecar_carries_the_migration_generation(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch)
    generation = distributed.bump_generation()

    distributed.write_checkpoint_meta(path, 10, [10])

    assert distributed.read_checkpoint_meta(path)["generation"] == generation


def test_missing_sidecar_reads_as_none(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch)

    assert distributed.read_checkpoint_meta(path) is None


def test_corrupt_sidecar_reads_as_none(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch)
    with open(distributed.meta_path(path), "w") as fh:
        fh.write("{not json")

    assert distributed.read_checkpoint_meta(path) is None


def test_write_leaves_no_temp_file_behind(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch)

    distributed.write_checkpoint_meta(path, 3, [3])

    leftovers = [n for n in os.listdir(os.path.dirname(path)) if n.endswith(".tmp")]
    assert leftovers == []


def test_rewrite_replaces_the_previous_step(tmp_path, monkeypatch):
    path = _use_pvc(tmp_path, monkeypatch)

    distributed.write_checkpoint_meta(path, 100, [100])
    distributed.write_checkpoint_meta(path, 200, [200])

    assert distributed.read_checkpoint_meta(path)["global_step"] == 200


# One pod sees the whole world: the per-rank directories share the PVC.
def test_world_steps_cover_every_rank(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch, rank=1)
    for rank, step in ((1, 14270), (2, 14270)):
        distributed.write_checkpoint_meta(_rank_ckpt(tmp_path, rank), step, [step])

    assert distributed.world_checkpoint_steps() == {"rank1": 14270, "rank2": 14270}


def test_world_steps_expose_divergence(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch, rank=1)
    distributed.write_checkpoint_meta(_rank_ckpt(tmp_path, 1), 14270, [14270])
    # A rank that was restarted on its own and reloaded from an older file. DDP
    # would keep all-reducing with it regardless; only this disagreement shows it.
    distributed.write_checkpoint_meta(_rank_ckpt(tmp_path, 2), 720, [720])

    steps = distributed.world_checkpoint_steps()

    assert steps == {"rank1": 14270, "rank2": 720}
    assert len(set(steps.values())) > 1


def test_world_steps_skip_unreadable_and_incomplete_sidecars(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch, rank=1)
    distributed.write_checkpoint_meta(_rank_ckpt(tmp_path, 1), 42, [42])
    with open(distributed.meta_path(_rank_ckpt(tmp_path, 2)), "w") as fh:
        fh.write("{not json")
    with open(distributed.meta_path(_rank_ckpt(tmp_path, 3)), "w") as fh:
        json.dump({"saved_at": 1.0}, fh)

    assert distributed.world_checkpoint_steps() == {"rank1": 42}


def test_world_steps_empty_on_a_fresh_pvc(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)

    assert distributed.world_checkpoint_steps() == {}


def test_world_steps_accepts_an_explicit_base(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)
    other = tmp_path / "elsewhere"
    other.mkdir()
    distributed.write_checkpoint_meta(str(other / "rank5" / "latest.pt"), 9, [9])

    assert distributed.world_checkpoint_steps(base=str(other)) == {"rank5": 9}
