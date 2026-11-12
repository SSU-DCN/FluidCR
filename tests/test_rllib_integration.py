"""Tests for the RLlib integration (fluidcr.rllib_integration).

A stand-in ``Algorithm`` replaces RLlib: what matters is the protocol FluidCR
relies on -- ``train()`` per iteration, ``iteration``, ``save_to_path`` and
``restore_from_path`` -- and the user's ``for i in range(n): algo.train()``
loop. No Ray install required.
"""

import importlib.util
import json
import os
import sys
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import fluidcr  # noqa: E402,F401
from fluidcr import _config, ray_integration, rllib_integration  # noqa: E402
from fluidcr.backends import pytorch as pt  # noqa: E402


class _Exited(Exception):
    pass


def _fake_algorithm_module():
    class Algorithm:
        def __init__(self):
            self.iteration = 0
            self.weights = 0

        def train(self):
            self.iteration += 1
            self.weights += 10
            return {"training_iteration": self.iteration}

        def save_to_path(self, path):
            os.makedirs(path)
            with open(os.path.join(path, "state.json"), "w") as fh:
                json.dump({"iteration": self.iteration, "weights": self.weights}, fh)

        def restore_from_path(self, path):
            with open(os.path.join(path, "state.json")) as fh:
                state = json.load(fh)
            self.iteration, self.weights = state["iteration"], state["weights"]

    module = types.ModuleType("ray.rllib.algorithms.algorithm")
    module.Algorithm = Algorithm
    return module


SCRIPT = """
import fluidcr


def run(algo_cls, n, request_after=None):
    algo = algo_cls()
    seen = []
    for i in range(n):
        algo.train()
        seen.append(i)
        if request_after is not None and i == request_after:
            fluidcr.rllib_integration.request_checkpoint()
    return algo, seen
"""


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(_config, "CHECKPOINT_PATH", str(tmp_path / "ckpt" / "job" / "latest.pt"))
    monkeypatch.setattr(rllib_integration, "_patched", False)
    monkeypatch.setattr(rllib_integration, "_loop_site", None)
    monkeypatch.setattr(rllib_integration, "_algorithms", rllib_integration.weakref.WeakSet())
    rllib_integration._requested.clear()
    for name in ("_saved_epoch", "_epoch_site", "_epoch_range_patch_consumed"):
        monkeypatch.setattr(pt, name, getattr(pt, name))

    def exit_for_snapshot():
        raise _Exited()

    monkeypatch.setattr(ray_integration, "exit_for_snapshot", exit_for_snapshot)
    script = tmp_path / "train_rl.py"
    script.write_text(SCRIPT)
    spec = importlib.util.spec_from_file_location("train_rl", script)
    user = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(user)
    yield user
    rllib_integration._requested.clear()


def test_checkpoint_between_iterations_and_resume(env):
    module = _fake_algorithm_module()
    rllib_integration._patch(module)
    Algorithm = module.Algorithm

    # Request after the 3rd iteration: served when the 4th train() starts, so
    # the script's code after the 3rd train() still ran.
    with pytest.raises(_Exited):
        env.run(Algorithm, 10, request_after=2)
    saved = rllib_integration.checkpoint_dir()
    with open(os.path.join(saved, "state.json")) as fh:
        assert json.load(fh) == {"iteration": 3, "weights": 30}
    with open(_config.CHECKPOINT_PATH + ".meta.json") as fh:
        assert json.load(fh)["global_step"] == 3

    # The driver comes back: restored on construction, loop resumes at 3.
    rllib_integration._requested.clear()
    algo, seen = env.run(Algorithm, 10)
    assert seen == list(range(3, 10))
    assert (algo.iteration, algo.weights) == (10, 100)


def test_fresh_run_without_checkpoint_is_untouched(env):
    module = _fake_algorithm_module()
    rllib_integration._patch(module)
    algo, seen = env.run(module.Algorithm, 4)
    assert seen == [0, 1, 2, 3]
    assert algo.iteration == 4
    assert not os.path.exists(rllib_integration.checkpoint_dir())


def test_pending_request_is_saved_when_the_script_ends(env):
    module = _fake_algorithm_module()
    rllib_integration._patch(module)
    algo, _ = env.run(module.Algorithm, 3, request_after=2)  # loop over: no next train()
    with pytest.raises(_Exited):
        rllib_integration.save_pending_on_exit()
    with open(os.path.join(rllib_integration.checkpoint_dir(), "state.json")) as fh:
        assert json.load(fh)["iteration"] == 3
    assert algo.iteration == 3


def test_driver_routes_sigusr1_to_rllib(monkeypatch, env):
    module = _fake_algorithm_module()
    rllib_integration._patch(module)
    algo = module.Algorithm()
    started = []
    monkeypatch.setattr(ray_integration, "_round_started", False)
    monkeypatch.setattr(ray_integration.atexit, "register", lambda fn: None)
    monkeypatch.setattr(rllib_integration, "wait_for_iteration_end", lambda timeout: started.append(timeout))
    monkeypatch.setattr(ray_integration, "_driver_round", lambda: started.append("generic"))
    ray_integration.driver_checkpoint_and_exit()
    assert rllib_integration._requested.is_set()
    assert "generic" not in started
    del algo


def test_restored_optimizer_keeps_plain_hyperparameters(monkeypatch):
    torch = pytest.importorskip("torch")

    class TorchLearner:
        """RLlib's _set_optimizer_state, reduced to what it does to the state."""

        def __init__(self, optimizer):
            self._named_optimizers = {"default_policy_default_optimizer": optimizer}

        def _set_optimizer_state(self, state):
            def to_tensor(x):
                if isinstance(x, dict):
                    return {k: to_tensor(v) for k, v in x.items()}
                if isinstance(x, (list, tuple)):
                    return type(x)(to_tensor(v) for v in x)
                if isinstance(x, float):
                    return torch.tensor(x)
                return x

            for name, entry in state.items():
                self._named_optimizers[name].load_state_dict(to_tensor(entry["state"]))

    module = types.ModuleType("ray.rllib.core.learner.torch.torch_learner")
    module.TorchLearner = TorchLearner
    rllib_integration._patch_torch_learner(module)

    param = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.Adam([param], lr=1e-3, foreach=True)
    param.grad = torch.ones(3)
    opt.step()
    saved = {"default_policy_default_optimizer": {"module_id": "default_policy", "state": opt.state_dict()}}

    TorchLearner(opt)._set_optimizer_state(saved)
    group = opt.param_groups[0]
    assert group["betas"] == (0.9, 0.999) and group["lr"] == 1e-3 and group["eps"] == 1e-8
    opt.step()  # raised "beta1 as a Tensor is not supported" without the patch
