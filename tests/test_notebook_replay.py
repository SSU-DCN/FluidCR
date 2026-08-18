"""Test the notebook replay log, which decides what a respawned worker re-runs.

The replay log is what stands in for a training script in the notebook case: get
its selection rules wrong and a migrated session either loses state (too few
cells replayed) or repeats side effects (too many).

    python tests/test_notebook_replay.py     # direct
    pytest tests/test_notebook_replay.py     # if pytest available
"""

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr.notebook.protocol import (  # noqa: E402
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_QUEUED,
    STATUS_RUNNING,
    SessionPaths,
)
from fluidcr.notebook.replay import ReplayEntry, ReplayLog  # noqa: E402


def _log(tmpdir):
    return ReplayLog(os.path.join(tmpdir, "replay.jsonl"))


def _add(log, seq, code="pass", tag=None, status=STATUS_DONE, replay=True):
    return log.append(
        ReplayEntry(
            seq=seq,
            job_id="job-%05d" % seq,
            code=code,
            tag=tag,
            replay=replay,
            status=status,
        )
    )


def test_done_and_running_replay_but_errors_do_not():
    tmpdir = tempfile.mkdtemp()
    try:
        log = _log(tmpdir)
        _add(log, 1, status=STATUS_DONE)
        _add(log, 2, status=STATUS_ERROR)
        _add(log, 3, status=STATUS_QUEUED)
        # The cell a migration interrupted: it must be re-run so the loop resumes.
        _add(log, 4, status=STATUS_RUNNING)

        seqs = [e.seq for e in log.replayable()]
        assert seqs == [1, 3, 4], seqs
    finally:
        shutil.rmtree(tmpdir)


def test_no_replay_entries_are_skipped():
    tmpdir = tempfile.mkdtemp()
    try:
        log = _log(tmpdir)
        _add(log, 1)
        _add(log, 2, replay=False)
        assert [e.seq for e in log.replayable()] == [1]
    finally:
        shutil.rmtree(tmpdir)


def test_tagged_cell_supersedes_earlier_versions():
    tmpdir = tempfile.mkdtemp()
    try:
        log = _log(tmpdir)
        _add(log, 1, code="model = 1", tag="setup")
        _add(log, 2, code="other = 2")
        _add(log, 3, code="model = 3", tag="setup")

        replayable = log.replayable()
        # Only the newest "setup" survives, so re-running a setup cell in the
        # notebook does not make the replay grow without bound.
        assert [e.seq for e in replayable] == [2, 3], [e.seq for e in replayable]
        assert replayable[-1].code == "model = 3"
    finally:
        shutil.rmtree(tmpdir)


def test_untagged_duplicates_all_replay_in_order():
    tmpdir = tempfile.mkdtemp()
    try:
        log = _log(tmpdir)
        _add(log, 1, code="a")
        _add(log, 2, code="b")
        _add(log, 3, code="c")
        assert [e.code for e in log.replayable()] == ["a", "b", "c"]
    finally:
        shutil.rmtree(tmpdir)


def test_log_survives_reload_and_status_updates():
    tmpdir = tempfile.mkdtemp()
    try:
        path = os.path.join(tmpdir, "replay.jsonl")
        log = ReplayLog(path)
        _add(log, 1, status=STATUS_RUNNING, tag="train")
        log.set_status("job-00001", STATUS_DONE)

        reloaded = ReplayLog(path)
        assert len(reloaded.entries()) == 1
        assert reloaded.entries()[0].status == STATUS_DONE
        assert reloaded.entries()[0].tag == "train"
        assert reloaded.next_seq() == 2
    finally:
        shutil.rmtree(tmpdir)


def test_truncated_final_line_is_tolerated():
    # A worker killed by os._exit(99) mid-append can leave a partial record.
    tmpdir = tempfile.mkdtemp()
    try:
        path = os.path.join(tmpdir, "replay.jsonl")
        log = ReplayLog(path)
        _add(log, 1, code="good")
        with open(path, "a") as fh:
            fh.write('{"seq": 2, "code": "trunc')

        reloaded = ReplayLog(path)
        assert [e.code for e in reloaded.entries()] == ["good"]
    finally:
        shutil.rmtree(tmpdir)


def test_reset_clears_the_log():
    tmpdir = tempfile.mkdtemp()
    try:
        log = _log(tmpdir)
        _add(log, 1)
        log.reset()
        assert log.entries() == []
        assert log.next_seq() == 1
    finally:
        shutil.rmtree(tmpdir)


def test_session_paths_stay_within_unix_socket_limit():
    # Unix socket paths are capped near 107 bytes; a long session name would
    # otherwise fail at bind() time with a confusing error.
    paths = SessionPaths("/tmp/fluidcr-notebook", "default")
    assert len(paths.socket_path) < 100, paths.socket_path
    assert paths.job_out_path("job-00001").endswith("jobs/job-00001.out")
    assert paths.cell_path(7).endswith("cells/cell_00007.py")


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
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
