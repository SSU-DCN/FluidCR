"""A survivor of a partial migration re-runs the pipeline schedule's first-step
initialization, so it meets the restored targets' fresh schedules.

On its first ``step()`` a ``torch.distributed.pipelining`` schedule exchanges a
warm-up send/recv with the neighbouring stages and, for a stage built without
``input_args``, the activation shapes. A restored target does that again; a
survivor would not, and the two sides wait on each other forever.

    pytest tests/test_pipeline_parallel_restore.py
"""

import os
import sys
import types
from datetime import timedelta

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import distributed as d  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


class _Stage:
    def __init__(self, runtime_shapes):
        self._fluidcr_runtime_shapes = runtime_shapes
        self.inputs_meta = ("in",)
        self._outputs_meta = ("out",)


class _SingleSchedule:
    def __init__(self, stage):
        self._stage = stage
        self._stage_forward_initialized = True
        self._stage_backward_initialized = True


class _MultiSchedule:
    def __init__(self, stages):
        self._stages = stages
        self._stages_forward_initialized = True
        self._stages_backward_initialized = True


def test_reset_clears_init_flags_and_runtime_shapes(monkeypatch):
    inferred, static = _Stage(True), _Stage(False)
    single, multi = _SingleSchedule(inferred), _MultiSchedule([static, _Stage(True)])
    monkeypatch.setattr(pt, "_tracked_pipeline_schedules", [lambda: single, lambda: multi])

    assert d.reset_pipeline_schedules() == 2

    assert not single._stage_forward_initialized and not single._stage_backward_initialized
    assert not multi._stages_forward_initialized and not multi._stages_backward_initialized
    assert inferred.inputs_meta is None and inferred._outputs_meta is None
    assert multi._stages[1].inputs_meta is None
    # Shapes passed by the user at construction are kept: a fresh stage has them too.
    assert static.inputs_meta == ("in",) and static._outputs_meta == ("out",)


def test_reset_without_schedules_is_a_no_op(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_pipeline_schedules", [lambda: None])
    assert d.reset_pipeline_schedules() == 0


def test_schedule_patch_tracks_every_subclass(monkeypatch):
    monkeypatch.setattr(pt, "_tracked_pipeline_schedules", [])

    class _PipelineSchedule:
        def __init__(self, n):
            self.n = n

    class Schedule1F1B(_PipelineSchedule):
        pass

    mod = types.ModuleType("fake_schedules")
    mod._PipelineSchedule = _PipelineSchedule
    pt._patch_pipeline_schedules(mod)
    pt._patch_pipeline_schedules(mod)  # idempotent

    s = Schedule1F1B(4)
    assert s.n == 4
    assert [r() for r in pt._tracked_pipeline_schedules] == [s]


def test_stage_patch_records_runtime_shape_inference():
    class PipelineStage:
        def __init__(self, input_args=None):
            self.inputs_meta = input_args

    mod = types.ModuleType("fake_stage")
    mod.PipelineStage = PipelineStage
    pt._patch_pipeline_stage(mod)

    assert PipelineStage()._fluidcr_runtime_shapes is True
    assert PipelineStage(input_args=("x",))._fluidcr_runtime_shapes is False


def test_real_torch_modules_are_patched():
    schedules = pytest.importorskip("torch.distributed.pipelining.schedules")
    stage = pytest.importorskip("torch.distributed.pipelining.stage")
    pt._patch_pipeline_schedules(schedules)
    pt._patch_pipeline_stage(stage)
    assert getattr(schedules._PipelineSchedule.__init__, "_fluidcr_patched", False)
    assert getattr(stage.PipelineStage.__init__, "_fluidcr_patched", False)


# -- 4 ranks over gloo, real torch.distributed.pipelining ---------------------

WORLD = 4
STEPS = 3


def _build(rank, device):
    """Stage *rank* of a 4-stage MLP, its schedule and its optimizer."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributed.pipelining import PipelineStage, Schedule1F1B

    torch.manual_seed(0)
    layers = [nn.Linear(16, 16) for _ in range(WORLD)]
    model = nn.Sequential(layers[rank], nn.Tanh())
    stage = PipelineStage(model, stage_index=rank, num_stages=WORLD, device=device)
    schedule = Schedule1F1B(stage, n_microbatches=4, loss_fn=F.mse_loss)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return model, stage, schedule, optimizer


def _new_schedule(model, rank, device):
    import torch.nn.functional as F
    from torch.distributed.pipelining import PipelineStage, Schedule1F1B

    stage = PipelineStage(model, stage_index=rank, num_stages=WORLD, device=device)
    return Schedule1F1B(stage, n_microbatches=4, loss_fn=F.mse_loss)


def _train(rank, schedule, optimizer, start, steps):
    losses_out = []
    for i in range(start, start + steps):
        gen = torch.Generator().manual_seed(i)
        x, y = torch.randn(4, 16, generator=gen), torch.randn(4, 16, generator=gen)
        losses = []
        if rank == 0:
            schedule.step(x)
        elif rank == WORLD - 1:
            schedule.step(target=y, losses=losses)
        else:
            schedule.step()
        optimizer.step()
        optimizer.zero_grad()
        if losses:
            losses_out.append(float(torch.stack(losses).mean()))
    return losses_out


def _worker(rank, port, migrate, ret):
    from torch.distributed import pipelining

    pt._patch_pipeline_schedules(pipelining.schedules)
    pt._patch_pipeline_stage(pipelining.stage)
    device = torch.device("cpu")
    timeout = timedelta(seconds=60)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=WORLD, timeout=timeout)
    model, _, schedule, optimizer = _build(rank, device)
    losses = _train(rank, schedule, optimizer, 0, STEPS)

    if migrate:
        # Every rank leaves the old process group, as the survivors do; ranks
        # 2 and 3 come back with a fresh schedule, as restored targets do.
        dist.destroy_process_group()
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port + 1}",
                                rank=rank, world_size=WORLD, timeout=timeout)
        if rank >= 2:
            schedule = _new_schedule(model, rank, device)
        else:
            d.reset_pipeline_schedules()

    losses += _train(rank, schedule, optimizer, STEPS, STEPS)
    ret[rank] = losses
    dist.destroy_process_group()


def _run(port, migrate):
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(_worker, args=(port, migrate, ret), nprocs=WORLD, join=True)
    return ret[WORLD - 1]


def test_partial_migration_resumes_the_pipeline_with_the_same_losses():
    pytest.importorskip("torch.distributed.pipelining")
    reference = _run(29741, migrate=False)
    migrated = _run(29743, migrate=True)
    assert len(reference) == 2 * STEPS
    assert migrated == reference
