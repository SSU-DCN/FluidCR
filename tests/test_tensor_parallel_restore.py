"""A restored partial-migration target builds its tensor-parallel model without
collectives.

``parallelize_module`` scatters every weight from rank 0 by default. The target
of a partial migration rebuilds its model while the survivors are training, so
that scatter would never be matched. Only on such a rank is ``src_data_rank``
forced to None; a fresh start and a full restore keep torch's default.

    pytest tests/test_tensor_parallel_restore.py
"""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

import fluidcr  # noqa: E402,F401
from fluidcr.backends import pytorch as pt  # noqa: E402


def _fake_tp_module():
    """A stand-in for torch.distributed.tensor.parallel recording each call."""
    calls = []

    def parallelize_module(module, device_mesh=None, parallelize_plan=None, *, src_data_rank=0):
        calls.append(src_data_rank)
        return module

    mod = types.ModuleType("fake_tp")
    mod.parallelize_module = parallelize_module
    return mod, calls


@pytest.fixture
def fresh_restore_state(monkeypatch):
    monkeypatch.setattr(pt, "_checkpoint_loaded", False)
    monkeypatch.setattr(pt, "_pending_checkpoint", None)
    monkeypatch.setattr(pt, "_cached_checkpoint", None)


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"partial_migration_target": True}, None),   # restored partial target
        ({"partial_migration_target": False}, 0),     # full restore
        ({}, 0),                                      # payload of an older FluidCR
        (None, 0),                                    # fresh start, no checkpoint
    ],
)
def test_src_data_rank_forced_only_on_partial_target(fresh_restore_state, monkeypatch, payload, expected):
    monkeypatch.setattr(pt, "_read_checkpoint", lambda: payload)
    mod, calls = _fake_tp_module()
    pt._patch_tensor_parallel(mod)
    mod.parallelize_module(object(), None, {})
    assert calls == [expected]


def test_explicit_none_is_left_alone(fresh_restore_state, monkeypatch):
    monkeypatch.setattr(pt, "_read_checkpoint", lambda: None)
    mod, calls = _fake_tp_module()
    pt._patch_tensor_parallel(mod)
    mod.parallelize_module(object(), None, {}, src_data_rank=None)
    assert calls == [None]


def test_not_forced_after_the_checkpoint_was_loaded(fresh_restore_state, monkeypatch):
    monkeypatch.setattr(pt, "_read_checkpoint", lambda: {"partial_migration_target": True})
    monkeypatch.setattr(pt, "_checkpoint_loaded", True)
    mod, calls = _fake_tp_module()
    pt._patch_tensor_parallel(mod)
    mod.parallelize_module(object(), None, {})
    assert calls == [0]


def test_payload_read_once_and_kept_for_the_restore(fresh_restore_state, monkeypatch):
    reads = []
    payload = {"partial_migration_target": True}

    def _read():
        reads.append(1)
        return payload

    monkeypatch.setattr(pt, "_read_checkpoint", _read)
    mod, _ = _fake_tp_module()
    pt._patch_tensor_parallel(mod)
    mod.parallelize_module(object(), None, {})
    mod.parallelize_module(object(), None, {})
    assert len(reads) == 1
    assert pt._cached_checkpoint is payload


def test_patch_is_idempotent():
    mod, _ = _fake_tp_module()
    pt._patch_tensor_parallel(mod)
    first = mod.parallelize_module
    pt._patch_tensor_parallel(mod)
    assert mod.parallelize_module is first


def test_payload_records_partial_target(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_models", [])
    monkeypatch.setattr(pt, "_tracked_optimizers", [])
    monkeypatch.setattr(pt, "_saving_as_partial_target", True)
    assert pt._checkpoint_payload()["partial_migration_target"] is True
    monkeypatch.setattr(pt, "_saving_as_partial_target", False)
    assert pt._checkpoint_payload()["partial_migration_target"] is False


def test_real_torch_module_is_patched():
    tp = pytest.importorskip("torch.distributed.tensor.parallel")
    pt._patch_tensor_parallel(tp)
    assert getattr(tp.parallelize_module, "_fluidcr_patched", False)
    assert sys.modules["torch.distributed.tensor.parallel.api"].parallelize_module is tp.parallelize_module
