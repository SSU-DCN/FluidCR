"""The training-loop scan is consulted on every range() call, so it must cache.

A resumed run routes every ``range()`` in every library through
``is_training_loop_site``. Re-parsing a multi-thousand-line library file each
time costs more than the training step it sits in.

    pytest tests/test_ast_scan_cache.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr import _ast_scan  # noqa: E402

LIBRARY_FILE = '''
def helper(n):
    for i in range(n):
        print(i)
    return [x for x in range(n)]
'''

TRAINING_FILE = '''
for epoch in range(10):
    for step, batch in enumerate(loader):
        pass
'''


def test_a_file_with_no_training_loop_is_parsed_only_once(tmp_path, monkeypatch):
    path = tmp_path / "library.py"
    path.write_text(LIBRARY_FILE, encoding="utf-8")
    monkeypatch.setattr(_ast_scan, "_scan_cache", {})
    parses = []
    original = _ast_scan.ast.parse
    monkeypatch.setattr(_ast_scan.ast, "parse", lambda src, *a, **kw: (parses.append(1), original(src, *a, **kw))[1])

    for _ in range(5):
        assert _ast_scan.is_training_loop_site(str(path), 3) is False

    assert len(parses) == 1


def test_a_file_with_a_training_loop_is_still_found_and_cached(tmp_path, monkeypatch):
    path = tmp_path / "train.py"
    path.write_text(TRAINING_FILE, encoding="utf-8")
    monkeypatch.setattr(_ast_scan, "_scan_cache", {})

    assert _ast_scan.is_training_loop_site(str(path), 2) is True
    assert _ast_scan.is_training_loop_site(str(path), 2) is True
    assert str(path.resolve()) in _ast_scan._scan_cache
