"""The epoch range() patch belongs to the user's training loop, nowhere else.

On a resumed run every ``range()`` in the process goes through the proxy.
Rewriting one inside a library -- transformers has loops shaped exactly like a
training loop in several model files -- changes that library's output, and
burns the one-shot patch so the real epoch loop never gets it.

    pytest tests/test_range_patch_scope.py
"""

import os
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fluidcr  # noqa: E402,F401  (patches builtins.range, as in a real run)
from fluidcr.backends import pytorch as pt  # noqa: E402

LOOKS_LIKE_TRAINING = textwrap.dedent('''
    def run(loader, n):
        seen = []
        for outer in range(n):
            for i, item in enumerate(loader):
                seen.append((outer, i))
        return seen
''')


@pytest.fixture(autouse=True)
def resumed_from_epoch_two(monkeypatch):
    monkeypatch.setattr(pt, "_saved_epoch", 2)
    monkeypatch.setattr(pt, "_steps_per_epoch", 4)
    monkeypatch.setattr(pt, "_epoch_range_patch_consumed", False)
    monkeypatch.setattr(pt, "_epoch_site", None)
    yield


def load_module(path, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_library_loop_shaped_like_a_training_loop_is_left_alone(tmp_path):
    lib_dir = tmp_path / "site-packages" / "somelib"
    lib_dir.mkdir(parents=True)
    path = lib_dir / "model.py"
    path.write_text(LOOKS_LIKE_TRAINING, encoding="utf-8")

    module = load_module(path, "somelib.model")
    outers = {outer for outer, _i in module.run([0, 1, 2, 3], 3)}

    assert outers == {0, 1, 2}


def test_the_users_own_loop_still_resumes(tmp_path):
    path = tmp_path / "train.py"
    path.write_text(LOOKS_LIKE_TRAINING, encoding="utf-8")

    module = load_module(path, "train")
    outers = {outer for outer, _i in module.run([0, 1, 2, 3], 3)}

    assert outers == {2}
