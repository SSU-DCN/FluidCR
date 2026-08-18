"""Test the auto-mode input transformer that routes cells to the GPU worker.

This function decides where every cell in the notebook runs, so the cases it must
leave alone matter as much as the ones it rewrites: routing a line magic would
break `%fluidcr auto off` and leave no way back.

    python tests/test_notebook_auto_mode.py     # direct
    pytest tests/test_notebook_auto_mode.py     # if pytest available
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr.notebook.magics import _auto_transformer, _set_auto  # noqa: E402


def _routed(source):
    lines = [line + "\n" for line in source.split("\n")]
    return _auto_transformer(lines)[0] == "%%fluidcr\n"


def test_ordinary_cell_is_routed():
    assert _routed("import torch\nmodel = torch.nn.Linear(4, 1).cuda()")
    assert _routed("for step, batch in enumerate(loader):\n    pass")
    assert _routed("x = 1")


def test_cell_body_is_preserved_when_routed():
    lines = ["import torch\n", "print(torch.__version__)\n"]
    result = _auto_transformer(lines)
    assert result == ["%%fluidcr\n"] + lines, result


def test_magics_and_shell_escapes_are_never_routed():
    # Routing these would break the escape hatch: %fluidcr auto off must always
    # reach the kernel.
    assert not _routed("%fluidcr auto off")
    assert not _routed("%fluidcr status")
    assert not _routed("%%fluidcr --tag setup\nimport torch")
    assert not _routed("%load_ext fluidcr.notebook")
    assert not _routed("%matplotlib inline")
    assert not _routed("!nvidia-smi")
    assert not _routed("?print")


def test_leading_blank_lines_do_not_hide_a_magic():
    assert not _routed("\n\n%fluidcr status")
    assert _routed("\n\nimport torch")


def test_indented_magic_is_still_detected():
    # IPython accepts leading whitespace before a magic.
    assert not _routed("    %fluidcr status")


def test_empty_cell_is_untouched():
    assert _auto_transformer([]) == []
    assert _auto_transformer(["\n"]) == ["\n"]
    assert _auto_transformer(["   \n"]) == ["   \n"]


def test_set_auto_without_shell_is_a_no_op():
    # Calling the toggle outside IPython must not raise.
    assert _set_auto(True) is False


class _FakeShell(object):
    def __init__(self):
        self.input_transformers_cleanup = []


def test_set_auto_installs_and_removes_the_transformer():
    import fluidcr.notebook.magics as m

    shell = _FakeShell()
    saved_shell, saved_state = m._shell, m._auto_enabled
    m._shell, m._auto_enabled = shell, False
    try:
        assert m._set_auto(True) is True
        assert shell.input_transformers_cleanup == [_auto_transformer]

        # Idempotent: turning it on twice must not stack transformers.
        assert m._set_auto(True) is True
        assert len(shell.input_transformers_cleanup) == 1

        assert m._set_auto(False) is False
        assert shell.input_transformers_cleanup == []

        # And off twice is harmless.
        assert m._set_auto(False) is False
    finally:
        m._shell, m._auto_enabled = saved_shell, saved_state


def _run_all():
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print("PASS %s" % name)
        except AssertionError as exc:
            failures += 1
            print("FAIL %s: %s" % (name, exc))
        except Exception as exc:  # noqa: BLE001 - surface harness errors too
            failures += 1
            print("ERROR %s: %s: %s" % (name, type(exc).__name__, exc))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
