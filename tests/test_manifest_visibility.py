"""Test that a rank waits for the migration manifest instead of guessing.

Found on a live two-node cluster: the manifest is written by one pod and read by
every other through its own NFS client, which caches directory lookups -- including
negative ones. The rank on the second node read the manifest a moment too early,
saw nothing, and fell back to the documented default of "all". It therefore treated
itself as a target of a round that only listed another rank: it dropped its VRAM and
reloaded from disk, turning a partial migration into a full one. Had that rank held
no checkpoint, it would have restarted at step 0 while the rest of the world resumed
at step N -- and DDP would have kept all-reducing without a word.

The all-reduce that triggers the round already proves the manifest exists, so a rank
that cannot see it should wait, not guess.

    pytest tests/test_manifest_visibility.py
"""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import distributed  # noqa: E402


def _use_pvc(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUIDCR_CHECKPOINT_DIR", str(tmp_path))


def test_existing_manifest_is_returned_without_waiting(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)
    distributed.write_manifest([1, 2])

    started = time.time()
    targets = distributed.read_migration_targets(wait_seconds=30)

    assert targets == [1, 2]
    assert time.time() - started < 1.0


# Legacy behaviour, unchanged: a caller that is merely looking gets an immediate
# answer and the documented "all" default.
def test_no_wait_keeps_the_immediate_default(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)

    started = time.time()

    assert distributed.read_migration_targets() == "all"
    assert time.time() - started < 0.5


def test_manifest_appearing_during_the_wait_is_picked_up(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)
    path = distributed.manifest_path()

    def write_later():
        # Bypass write_manifest: it would re-resolve the path from the environment,
        # which monkeypatch only guarantees on the main thread.
        with open(path, "w") as fh:
            fh.write('{"targets": [1]}')

    timer = threading.Timer(0.5, write_later)
    timer.start()
    try:
        targets = distributed.read_migration_targets(wait_seconds=10)
    finally:
        timer.cancel()

    assert targets == [1]


def test_wait_gives_up_and_falls_back(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)

    started = time.time()
    targets = distributed.read_migration_targets(wait_seconds=0.5)
    elapsed = time.time() - started

    assert targets == "all"
    assert 0.4 < elapsed < 5.0


def test_unparseable_manifest_also_falls_back_after_waiting(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)
    with open(distributed.manifest_path(), "w") as fh:
        fh.write("{truncated")

    assert distributed.read_migration_targets(wait_seconds=0.4) == "all"


# A partially written manifest becomes valid once the writer's rename lands, so a
# retry has to re-read rather than cache the first failure.
def test_truncated_manifest_that_becomes_valid_is_read(tmp_path, monkeypatch):
    _use_pvc(tmp_path, monkeypatch)
    path = distributed.manifest_path()
    with open(path, "w") as fh:
        fh.write("{truncated")

    def fix_later():
        with open(path, "w") as fh:
            fh.write('{"targets": [2]}')

    timer = threading.Timer(0.5, fix_later)
    timer.start()
    try:
        assert distributed.read_migration_targets(wait_seconds=10) == [2]
    finally:
        timer.cancel()


def test_refresh_dir_cache_survives_a_missing_directory():
    # Called on every retry, so it must never raise on a path whose parent is gone.
    distributed._refresh_dir_cache("/nonexistent-dir-xyz/migration-manifest.json")
