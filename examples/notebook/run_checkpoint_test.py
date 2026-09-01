#!/usr/bin/env python3
"""
run_checkpoint_test.py -- drive one FluidCR checkpoint/resume cycle against a
notebook kernel pod and report whether the training cell actually resumed.

Runs from outside the cluster and talks to the pod through kubectl, the same way
an operator would. Use it while checkpoint_demo_cell.py is running in a
``%%fluidcr`` cell.

What one cycle does:

  1. record the worker's generation and pid;
  2. POST a checkpoint (via fluidcr-ctrl in the pod) -- the worker saves state and
     exits, which is what frees the CUDA context;
  3. verify the lock file appeared and the worker process is gone. At this instant
     the pod holds only CPU-only processes, which is the window a real migration
     uses to CRIU-dump and restore it on another node;
  4. release the lock, so the Launcher respawns the worker;
  5. verify the new generation replayed the recorded cells and the training loop
     picked up where it stopped, instead of restarting from step 0.

Usage:

    # inspect only, changes nothing
    python examples/notebook/run_checkpoint_test.py --status

    # one full checkpoint/resume cycle
    python examples/notebook/run_checkpoint_test.py

    # pause between dump and restore, to CRIU the pod by hand in between
    python examples/notebook/run_checkpoint_test.py --hold

Exit code is 0 only when every check passes.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

DEFAULT_SESSION_DIR = "/tmp/fluidcr-notebook/default"
DEFAULT_CHECKPOINT_PATH = "/checkpoint/notebook/latest.pt"
DEFAULT_STEP_LOG = "/checkpoint/demo-steps.txt"

KERNEL_LABEL = "component=kernel"

# How long to wait for the respawned worker to replay its way back to the
# interrupted cell and announce the resume.
_MARKER_TIMEOUT = 180.0

_PASS = "PASS"
_FAIL = "FAIL"
_INFO = "info"


class Checks(object):
    """Collects check outcomes so the script can exit non-zero on any failure."""

    def __init__(self) -> None:
        self.failures = 0

    def record(self, ok: bool, title: str, detail: str = "") -> bool:
        if not ok:
            self.failures += 1
        print("  [%s] %s%s" % (_PASS if ok else _FAIL, title, " -- " + detail if detail else ""))
        return ok

    def note(self, title: str) -> None:
        print("  [%s] %s" % (_INFO, title))


# ---------------------------------------------------------------------------
# kubectl helpers
# ---------------------------------------------------------------------------


def kubectl(args: List[str], timeout: float = 60.0) -> Tuple[int, str, str]:
    proc = subprocess.run(
        ["kubectl"] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


def kexec(
    ns: str, pod: str, command: List[str], container: Optional[str] = None,
    timeout: float = 60.0,
) -> Tuple[int, str, str]:
    args = ["-n", ns, "exec", pod]
    # Naming the container keeps kubectl from writing its "Defaulted container ..."
    # notice to stderr, which would otherwise be reported as check detail.
    if container:
        args += ["-c", container]
    return kubectl(args + ["--"] + command, timeout=timeout)


def pod_container(ns: str, pod: str) -> Optional[str]:
    rc, out, _err = kubectl(
        ["-n", ns, "get", "pod", pod, "-o", "jsonpath={.spec.containers[0].name}"]
    )
    return out.strip() or None if rc == 0 else None


def find_kernel_pod(ns: Optional[str]) -> Tuple[str, str]:
    """Return (namespace, pod) for a Running kernel pod."""
    args = ["get", "pods", "-l", KERNEL_LABEL, "-o", "json"]
    args += ["-n", ns] if ns else ["-A"]
    rc, out, err = kubectl(args)
    if rc != 0:
        sys.exit("kubectl failed: %s" % err.strip())

    running = [
        item
        for item in json.loads(out).get("items", [])
        if item.get("status", {}).get("phase") == "Running"
    ]
    if not running:
        sys.exit(
            "no Running pod with label %s found%s.\n"
            "Start a kernel from the notebook first."
            % (KERNEL_LABEL, "" if ns is None else " in namespace " + ns)
        )
    if len(running) > 1 and ns is None:
        names = ", ".join(
            "%s/%s" % (p["metadata"]["namespace"], p["metadata"]["name"]) for p in running
        )
        sys.exit("several kernel pods found; pick one with --namespace/--pod: %s" % names)

    pod = running[0]
    return pod["metadata"]["namespace"], pod["metadata"]["name"]


def read_remote_file(ns: str, pod: str, path: str, container: Optional[str] = None) -> Optional[str]:
    rc, out, _err = kexec(ns, pod, ["cat", path], container=container)
    return out if rc == 0 else None


def read_remote_json(ns: str, pod: str, path: str, container: Optional[str] = None) -> Optional[Dict]:
    raw = read_remote_file(ns, pod, path, container)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def remote_exists(ns: str, pod: str, path: str, container: Optional[str] = None) -> bool:
    rc, _out, _err = kexec(ns, pod, ["test", "-e", path], container=container)
    return rc == 0


# ---------------------------------------------------------------------------
# FluidCR session state
# ---------------------------------------------------------------------------


class Session(object):
    def __init__(self, ns: str, pod: str, session_dir: str, checkpoint_path: str,
                 step_log: str, container: Optional[str] = None) -> None:
        self.ns = ns
        self.pod = pod
        self.container = container
        self.session_dir = session_dir
        self.checkpoint_path = checkpoint_path
        self.step_log = step_log

    @property
    def lock_path(self) -> str:
        return os.path.join(os.path.dirname(self.checkpoint_path), "lock")

    def exists(self, path: str) -> bool:
        return remote_exists(self.ns, self.pod, path, self.container)

    def pid_alive(self, pid: int) -> bool:
        return self.exists("/proc/%d" % pid)

    def worker_meta(self) -> Optional[Dict]:
        return read_remote_json(
            self.ns, self.pod, os.path.join(self.session_dir, "worker.json"), self.container
        )

    def replay_entries(self) -> List[Dict]:
        raw = read_remote_file(
            self.ns, self.pod, os.path.join(self.session_dir, "replay.jsonl"), self.container
        )
        if not raw:
            return []
        entries = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
        return entries

    def running_job(self) -> Optional[Dict]:
        for entry in self.replay_entries():
            if entry.get("status") == "running":
                return entry
        return None

    def job_output(self, job_id: str) -> str:
        path = os.path.join(self.session_dir, "jobs", job_id + ".out")
        return read_remote_file(self.ns, self.pod, path, self.container) or ""

    def job_status(self, job_id: str) -> Optional[Dict]:
        path = os.path.join(self.session_dir, "jobs", job_id + ".json")
        return read_remote_json(self.ns, self.pod, path, self.container)

    def steps(self) -> List[Tuple[int, int]]:
        """Return (epoch, step) pairs the demo cell has logged."""
        raw = read_remote_file(self.ns, self.pod, self.step_log, self.container) or ""
        pairs = []
        for line in raw.split("\n"):
            fields = line.split()
            if len(fields) == 2:
                try:
                    pairs.append((int(fields[0]), int(fields[1])))
                except ValueError:
                    continue
        return pairs

    def gpu_worker_pids(self) -> List[int]:
        """Worker pids holding an open /dev/nvidia* fd, seen from inside the pod."""
        script = (
            "for p in $(ls /proc 2>/dev/null | grep '^[0-9]'); do "
            'n=$(ls -l /proc/$p/fd 2>/dev/null | grep -c /dev/nvidia); '
            '[ "$n" -gt 0 ] && echo $p; done; true'
        )
        rc, out, _err = kexec(self.ns, self.pod, ["sh", "-c", script], self.container)
        if rc != 0:
            return []
        return [int(x) for x in out.split() if x.isdigit()]

    # -- actions ---------------------------------------------------------

    def checkpoint(self, pid: Optional[int]) -> Tuple[int, str, str]:
        command = ["fluidcr-ctrl", "checkpoint"]
        command += ["--pid", str(pid)] if pid else ["--all"]
        return kexec(self.ns, self.pod, command, self.container, timeout=360.0)

    def resume(self) -> Tuple[int, str, str]:
        return kexec(self.ns, self.pod, ["fluidcr-ctrl", "resume", "--all"], self.container, timeout=120.0)

    def wait_for_lock(self, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.exists(self.lock_path):
                return True
            time.sleep(1)
        return False

    def wait_for_output(self, job_id: str, needle: str, timeout: float) -> str:
        """Poll a job's output until *needle* shows up, or the timeout expires.

        A respawned worker replays the recorded cells in order, so the resume
        marker for the interrupted cell only appears once the cells before it
        have been re-run. Waiting for the generation to change is not enough.
        """
        deadline = time.time() + timeout
        output = ""
        while time.time() < deadline:
            output = self.job_output(job_id)
            if needle in output:
                return output
            time.sleep(2)
        return output

    def wait_for_generation(self, previous: int, timeout: float) -> Optional[int]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            meta = self.worker_meta() or {}
            try:
                generation = int(meta.get("generation", 0))
            except (TypeError, ValueError):
                generation = 0
            if generation > previous:
                return generation
            time.sleep(2)
        return None


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_status(session: Session) -> None:
    print("Pod: %s/%s" % (session.ns, session.pod))
    meta = session.worker_meta()
    if meta is None:
        print(
            "  no worker.json under %s -- the extension has not started a worker.\n"
            "  Run `%%fluidcr status` in the notebook." % session.session_dir
        )
        return
    print("  worker pid   : %s" % meta.get("pid"))
    print("  launcher pid : %s" % meta.get("ppid"))
    print("  generation   : %s" % meta.get("generation"))
    print("  gpu pids     : %s" % (session.gpu_worker_pids() or "(none holding /dev/nvidia*)"))
    print("  lock present : %s" % session.exists(session.lock_path))
    print("  checkpoint   : %s" % session.exists(session.checkpoint_path))

    entries = session.replay_entries()
    print("  replay log   : %d entry(ies)" % len(entries))
    for entry in entries:
        print(
            "    seq=%-3s gen=%-3s status=%-8s tag=%s"
            % (entry.get("seq"), entry.get("generation"), entry.get("status"), entry.get("tag"))
        )
    steps = session.steps()
    if steps:
        print("  demo steps   : %d logged, last=%s" % (len(steps), steps[-1]))


def _run_start(steps: List[Tuple[int, int]]) -> int:
    """Index at which the current pass over the dataset began."""
    for index in range(len(steps) - 1, -1, -1):
        if steps[index] == (0, 0):
            return index
    return 0


def report_resume(session: Session, checks: Checks, job_id: str, generation: int,
                  steps_before: List[Tuple[int, int]]) -> None:
    """Check that the interrupted cell resumed rather than restarted."""
    marker = "resumed on worker generation %d" % generation
    output = session.wait_for_output(job_id, marker, _MARKER_TIMEOUT)

    checks.record(
        marker in output,
        "worker announced the resume in the cell output",
    )

    status = session.job_status(job_id) or {}
    checks.record(
        status.get("status") in ("running", "done"),
        "job is running or finished after the resume",
        "status=%s" % status.get("status"),
    )

    steps_after = session.steps()
    checks.record(
        len(steps_after) > len(steps_before),
        "training advanced past the checkpoint",
        "%d -> %d steps" % (len(steps_before), len(steps_after)),
    )

    # The decisive one: a restart-from-zero would train batch 0 of epoch 0 twice.
    # The step log sits on the checkpoint volume and is never truncated, so
    # compare only the run under test -- it began at the last (0, 0) logged
    # before the checkpoint was taken. A restart after the resume adds a second
    # (0, 0) inside that window, which is exactly what this check is for.
    run = steps_after[_run_start(steps_before):]
    duplicates = [pair for pair in set(run) if run.count(pair) > 1]
    checks.record(
        not duplicates,
        "no (epoch, step) was trained twice -- the loop resumed, not restarted",
        "duplicates: %s" % duplicates[:5] if duplicates else "",
    )

    if "skipping" in output:
        checks.note("payload reported a dataloader skip on resume")
    else:
        checks.note(
            "no 'skipping' line in the output; the Launcher only forwards payload "
            "logs when started with --debug (FLUIDCR_NOTEBOOK_LAUNCHER_DEBUG=1)"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def follow_output(session: Session, job_id: Optional[str]) -> int:
    """Tail a job's output without touching the kernel.

    The output lives in a file, so reading it needs no cooperation from the
    notebook -- which matters exactly when a cell is blocked following it.
    """
    if job_id is None:
        entries = session.replay_entries()
        if not entries:
            print("no job yet in %s" % session.session_dir)
            return 1
        running = [e for e in entries if e.get("status") == "running"]
        chosen = running[0] if running else max(entries, key=lambda e: e.get("seq", 0))
        job_id = chosen["job_id"]
        print("following %s (status=%s)\n" % (job_id, chosen.get("status")))

    offset = 0
    while True:
        raw = session.job_output(job_id)
        if len(raw) > offset:
            sys.stdout.write(raw[offset:])
            sys.stdout.flush()
            offset = len(raw)
        status = session.job_status(job_id) or {}
        if status.get("status") in ("done", "error"):
            print("\n[job %s: %s]" % (job_id, status.get("status")))
            return 0
        try:
            time.sleep(2)
        except KeyboardInterrupt:
            print("\n[detached; the job keeps running]")
            return 0


def run_cycle(session: Session, args: argparse.Namespace) -> int:
    checks = Checks()

    print("Pod: %s/%s" % (session.ns, session.pod))
    meta = session.worker_meta()
    if meta is None:
        sys.exit(
            "no worker.json under %s -- no worker is running. Run a %%fluidcr cell "
            "or `%%fluidcr start` first." % session.session_dir
        )

    worker_pid = int(meta["pid"])
    generation = int(meta.get("generation", 0))
    print("Worker pid %d, generation %d\n" % (worker_pid, generation))

    job = session.running_job()
    if job is None:
        checks.note(
            "no cell is running; the checkpoint/respawn cycle is still exercised, "
            "but there is no resume to verify. Start checkpoint_demo_cell.py for "
            "the full test."
        )
    else:
        print("Running cell: %s (tag=%s)" % (job["job_id"], job.get("tag")))
    steps_before = session.steps()
    if steps_before:
        print("Steps logged so far: %d (last %s)\n" % (len(steps_before), steps_before[-1]))

    # -- 1. checkpoint -------------------------------------------------------
    print("1) requesting checkpoint")
    gpu_pids = session.gpu_worker_pids()
    # `--all` only signals workers holding a /dev/nvidia* fd, so a CPU-only worker
    # is skipped. Target the pid directly in that case.
    target = None if worker_pid in gpu_pids else worker_pid
    if target is not None:
        checks.note(
            "worker is not holding a GPU fd (CPU-only run?); signalling pid %d "
            "directly instead of using --all" % worker_pid
        )
    rc, out, err = session.checkpoint(target)
    print((out or err).strip())
    checks.record(rc == 0, "fluidcr-ctrl checkpoint returned 0", err.strip() if rc != 0 else "")

    # -- 2. the CPU-only window ---------------------------------------------
    print("\n2) verifying the pod reached the snapshot-safe state")
    checks.record(
        session.wait_for_lock(args.lock_timeout),
        "lock file appeared at %s" % session.lock_path,
    )
    checks.record(
        not session.pid_alive(worker_pid),
        "worker process %d is gone (CUDA context freed)" % worker_pid,
    )
    remaining = session.gpu_worker_pids()
    checks.record(
        not remaining,
        "no process in the pod holds /dev/nvidia* any more",
        "still holding: %s" % remaining if remaining else "",
    )
    checks.record(
        session.exists(session.checkpoint_path),
        "checkpoint written to %s" % session.checkpoint_path,
    )

    if args.hold:
        print(
            "\n--hold: the pod is now snapshot-safe. CRIU/restore it elsewhere, then "
            "press Enter to release the lock."
        )
        try:
            input()
        except EOFError:
            pass

    # -- 3. resume ----------------------------------------------------------
    print("\n3) releasing the lock so the Launcher respawns the worker")
    rc, out, err = session.resume()
    print((out or err).strip())
    checks.record(rc == 0, "fluidcr-ctrl resume returned 0", err.strip() if rc != 0 else "")

    new_generation = session.wait_for_generation(generation, args.respawn_timeout)
    checks.record(
        new_generation is not None,
        "worker respawned with a new generation",
        "was %d" % generation,
    )

    # -- 4. resume verification ---------------------------------------------
    if new_generation is not None and job is not None:
        print("\n4) verifying the interrupted cell resumed (generation %d)" % new_generation)
        # Give the replay time to re-run the setup cells and re-enter the loop.
        time.sleep(args.settle)
        report_resume(session, checks, job["job_id"], new_generation, steps_before)
    elif new_generation is not None:
        print("\n4) skipped: nothing was running to resume")

    print(
        "\n%s (%d check(s) failed)"
        % ("ALL CHECKS PASSED" if checks.failures == 0 else "FAILURES PRESENT", checks.failures)
    )
    return 1 if checks.failures else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("-n", "--namespace", default=None, help="kernel pod namespace")
    parser.add_argument("-p", "--pod", default=None, help="kernel pod name")
    parser.add_argument("--status", action="store_true", help="inspect only, change nothing")
    parser.add_argument(
        "--follow",
        action="store_true",
        help="tail a job's output from outside the pod, changing nothing. Useful "
             "while a notebook cell is busy following it: a notebook runs cells "
             "serially, so it cannot show you anything else.",
    )
    parser.add_argument("--job", default=None, help="job id for --follow (default: latest)")
    parser.add_argument(
        "--hold",
        action="store_true",
        help="pause while the pod is snapshot-safe so it can be CRIU'd by hand",
    )
    parser.add_argument("--session-dir", default=DEFAULT_SESSION_DIR)
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--step-log", default=DEFAULT_STEP_LOG)
    parser.add_argument("--lock-timeout", type=float, default=300.0)
    parser.add_argument("--respawn-timeout", type=float, default=600.0)
    parser.add_argument(
        "--settle", type=float, default=15.0, help="seconds to let the replay run before checking"
    )
    args = parser.parse_args(argv)

    if args.pod and not args.namespace:
        parser.error("--pod requires --namespace")

    if args.pod:
        ns, pod = args.namespace, args.pod
    else:
        ns, pod = find_kernel_pod(args.namespace)

    session = Session(
        ns, pod, args.session_dir, args.checkpoint_path, args.step_log,
        container=pod_container(ns, pod),
    )

    if args.status:
        print_status(session)
        return 0
    if args.follow:
        return follow_output(session, args.job)
    return run_cycle(session, args)


if __name__ == "__main__":
    sys.exit(main())
