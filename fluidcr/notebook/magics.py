"""
fluidcr.notebook.magics -- IPython magics for FluidCR notebook sessions.

Load in a notebook running on a JEG kernel pod::

    %load_ext fluidcr.notebook

Then run GPU code on the migratable worker instead of in the kernel::

    %%fluidcr --tag setup
    import torch
    model = torch.nn.Linear(128, 1).cuda()
    optimizer = torch.optim.Adam(model.parameters())

    %%fluidcr
    for epoch in range(100):
        for step, (x, y) in enumerate(loader):
            ...

Tagging a setup cell makes re-running it supersede the previous version in the
replay log instead of stacking another copy, which keeps post-migration replay
short and idempotent.
"""

import argparse
import shlex
import sys
from typing import Any, List, Optional

from fluidcr.notebook.client import SessionError, get_session
from fluidcr.notebook.protocol import WorkerUnavailable


class _ArgumentError(Exception):
    """Raised instead of exiting the kernel when magic arguments are invalid."""


# ---------------------------------------------------------------------------
# Auto mode
# ---------------------------------------------------------------------------
#
# Opt-in: route every ordinary cell to the worker so GPU cells need no marker.
# Off by default, because the marker is what tells you which of the two Python
# namespaces a cell runs in -- and because a routed cell returns streamed text,
# so rich display (DataFrame HTML, inline plots) is lost. Cells starting with
# %, !, or ? are never routed, which keeps the magics themselves and any local
# analysis working.

_shell = None  # type: Any
_auto_enabled = False


def _auto_transformer(lines: List[str]) -> List[str]:
    """Prepend ``%%fluidcr`` to an ordinary cell. IPython input transformer."""
    if not lines:
        return lines
    first = ""
    for line in lines:
        if line.strip():
            first = line.lstrip()
            break
    if not first or first.startswith(("%", "!", "?")):
        return lines
    return ["%%fluidcr\n"] + list(lines)


def _set_auto(enabled: bool) -> bool:
    """Install or remove the auto-routing transformer. Returns the new state."""
    global _auto_enabled
    if _shell is None:
        print("[FluidCR] auto mode needs the IPython extension to be loaded.")
        return _auto_enabled

    transformers = _shell.input_transformers_cleanup
    present = _auto_transformer in transformers

    if enabled and not present:
        transformers.append(_auto_transformer)
    elif not enabled and present:
        transformers.remove(_auto_transformer)

    _auto_enabled = enabled
    return _auto_enabled


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that reports errors without calling ``sys.exit``."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise _ArgumentError(message)

    def exit(self, status: int = 0, message: Optional[str] = None) -> Any:  # type: ignore[override]
        raise _ArgumentError(message or "")


def _cell_parser() -> _Parser:
    parser = _Parser(prog="%%fluidcr", add_help=False)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--no-replay", dest="replay", action="store_false")
    parser.add_argument(
        "--detach", "--async", dest="detach", action="store_true"
    )
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--help", "-h", dest="show_help", action="store_true")
    return parser


_CELL_USAGE = """%%fluidcr [--tag NAME] [--no-replay] [--detach] [--timeout SEC]

Run the cell body on the FluidCR GPU worker.

  --tag NAME     Name this cell; re-running it supersedes the earlier version
                 in the replay log instead of appending another copy.
  --no-replay    Do not re-execute this cell after a migration.
  --detach       Submit and return immediately (follow later with
                 `%fluidcr follow JOB_ID`).
  --timeout SEC  Stop following after SEC seconds; the job keeps running.
"""

_LINE_USAGE = """%fluidcr <command>

  status            Show worker, CUDA, replay and checkpoint state.
  auto on|off       Route every ordinary cell to the worker, so GPU cells need
                    no %%fluidcr marker. Cells starting with %, ! or ? still run
                    in the kernel. Note that routed cells return plain text, so
                    rich display (inline plots, DataFrame HTML) is lost.
  start             Start the worker if it is not running.
  stop              Ask the worker to shut down.
  restart           Restart the worker (its cells are replayed).
  reset             Clear the worker namespace and replay log.
  interrupt         Interrupt the cell currently running on the worker.
  vars              List variables in the worker namespace.
  get NAME          Show repr(NAME) from the worker namespace.
  replay            Show the replay log.
  follow [JOB_ID]   Reattach to a job's output, defaulting to the running one.
                    Use after a migration or a browser reload, when the front-end
                    has lost track of which cell the output belongs to.
  logs [N]          Show the last N lines of the worker log.
"""


def _print_status(info: dict) -> None:
    cuda = info.get("cuda", {}) or {}
    lines = [
        "FluidCR notebook session",
        "  session dir     : %s" % info.get("session"),
        "  worker pid      : %s (launcher pid %s)"
        % (info.get("pid"), info.get("ppid")),
        "  generation      : %s" % info.get("generation"),
        "  payload active  : %s" % info.get("payload_active"),
        "  checkpoint path : %s" % (info.get("checkpoint_path") or "(default)"),
        "  cwd             : %s" % info.get("cwd"),
        "  replay entries  : %s" % info.get("replay_entries"),
        "  current job     : %s" % (info.get("current_job") or "-"),
        "  replaying       : %s" % info.get("replaying"),
        "  cuda            : %s"
        % (
            "not initialised"
            if not cuda.get("torch_imported")
            else "available=%s count=%s %s"
            % (
                cuda.get("available"),
                cuda.get("device_count"),
                cuda.get("device_name", ""),
            )
        ),
    ]
    print("\n".join(lines))
    if info.get("payload_active") is False:
        print(
            "\nWARNING: the FluidCR payload is inert in the worker; migration "
            "will not work. The worker must be started by fluidcr-launcher."
        )


def _worker_state(session: Any) -> str:
    """Classify the session without blocking.

    A live Launcher with no reachable worker means the worker exited for
    checkpointing and has not been respawned yet.
    """
    if session.worker_alive():
        return "ready"
    if session.launcher_alive():
        return "migrating"
    return "stopped"


# Interactive commands wait only briefly. Blocking a notebook cell for the full
# migration timeout with no output would look like a hang; a training cell submitted
# through %%fluidcr is the only thing that should wait that long.
_INTERACTIVE_WAIT = 120.0


def _require_worker(session: Any, wait: float = _INTERACTIVE_WAIT) -> bool:
    """Ensure a worker is reachable for an interactive command."""
    state = _worker_state(session)
    if state == "ready":
        return True
    if state == "migrating":
        print(
            "[FluidCR] worker is away for migration; waiting up to %.0fs..." % wait
        )
        if session.wait_for_worker(timeout=wait):
            return True
        print("[FluidCR] worker has not come back yet; try again shortly.")
        return False
    try:
        session.start()
    except SessionError as exc:
        print("[FluidCR] could not start worker: %s" % exc, file=sys.stderr)
        return False
    return True


def _run_line_command(argv: List[str]) -> Any:
    session = get_session()

    if not argv or argv[0] in ("help", "-h", "--help"):
        print(_LINE_USAGE)
        return None

    command = argv[0]
    rest = argv[1:]

    if command == "status":
        # Never blocks: reporting the migration state IS the useful answer here.
        state = _worker_state(session)
        if state != "ready":
            print(
                "FluidCR notebook session\n"
                "  session dir     : %s\n"
                "  worker          : %s"
                % (
                    session.session.root,
                    "away for migration (launcher alive, waiting for respawn)"
                    if state == "migrating"
                    else "not running -- start it with `%fluidcr start`",
                )
            )
            return None
        try:
            _print_status(session.info())
        except (SessionError, WorkerUnavailable) as exc:
            print("worker not available: %s" % exc)
        return None

    if command == "auto":
        if not rest or rest[0] not in ("on", "off"):
            print(
                "usage: %%fluidcr auto on|off   (currently %s)"
                % ("on" if _auto_enabled else "off")
            )
            return None
        want = rest[0] == "on"
        if _set_auto(want) == want:
            if want:
                _require_worker(session)
                print(
                    "[FluidCR] auto mode ON -- ordinary cells now run on the "
                    "worker. Cells starting with %, ! or ? still run in the "
                    "kernel. Rich display is not available for routed cells."
                )
            else:
                print("[FluidCR] auto mode OFF -- use %%fluidcr per cell again.")
        return None

    if command == "start":
        if _require_worker(session):
            _print_status(session.info())
        return None

    if command == "stop":
        print(session.shutdown())
        return None

    if command == "restart":
        session.restart()
        _print_status(session.info())
        return None

    if command == "reset":
        if _require_worker(session):
            print(session.reset())
        return None

    if command == "interrupt":
        print(session.interrupt())
        return None

    if command == "vars":
        if not _require_worker(session):
            return None
        variables = session.variables()
        if not variables:
            print("(worker namespace is empty)")
        for item in variables:
            print("  %-24s %s" % (item["name"], item["type"]))
        return None

    if command == "get":
        if not rest:
            print("usage: %fluidcr get NAME")
            return None
        if not _require_worker(session):
            return None
        response = session.get(rest[0])
        print(response.get("repr") if response.get("ok") else response.get("error"))
        return None

    if command == "replay":
        entries = session.replay_summary()
        if not entries:
            print("(replay log is empty)")
        for entry in entries:
            print(
                "  seq=%-4d gen=%-3s status=%-8s replay=%-5s tag=%s"
                % (
                    entry["seq"],
                    entry["generation"],
                    entry["status"],
                    entry["replay"],
                    entry["tag"],
                )
            )
        return None

    if command == "follow":
        if rest:
            job_id = rest[0]
        else:
            job = session.latest_job()
            if job is None:
                print("no job to follow yet; run a %%fluidcr cell first")
                return None
            job_id = job["job_id"]
            print("[FluidCR] following %s (%s)" % (job_id, job["status"]))
        result = session.follow(job_id)
        if result.get("error"):
            print("[FluidCR] %s" % result["error"])
        return None

    if command == "logs":
        count = 50
        if rest:
            try:
                count = int(rest[0])
            except ValueError:
                pass
        text = session.worker_log(count)
        print(text if text else "(worker log is empty)")
        return None

    print("unknown command %r\n\n%s" % (command, _LINE_USAGE))
    return None


def _run_cell(line: str, cell: str) -> Any:
    parser = _cell_parser()
    try:
        args = parser.parse_args(shlex.split(line or ""))
    except _ArgumentError as exc:
        print("%s\n\n%s" % (exc, _CELL_USAGE), file=sys.stderr)
        return None

    if args.show_help:
        print(_CELL_USAGE)
        return None

    if not (cell or "").strip():
        return None

    session = get_session()
    if _worker_state(session) == "migrating":
        # Unlike the interactive commands, a cell waits out the whole migration --
        # but say so, or the cell just looks stuck.
        print(
            "[FluidCR] worker is away for migration; the cell will run once it is "
            "restored."
        )
    try:
        session.ensure_started()
    except SessionError as exc:
        print("[FluidCR] could not start worker: %s" % exc, file=sys.stderr)
        return None

    if args.detach:
        submitted = session.submit(cell, tag=args.tag, replay=args.replay)
        print(
            "[FluidCR] submitted %s (follow with: %%fluidcr follow %s)"
            % (submitted["job_id"], submitted["job_id"])
        )
        return submitted

    result = session.run(
        cell,
        tag=args.tag,
        replay=args.replay,
        follow=True,
        timeout=args.timeout,
    )
    if result.get("error"):
        print("[FluidCR] %s" % result["error"], file=sys.stderr)
    return None


# ---------------------------------------------------------------------------
# IPython registration
# ---------------------------------------------------------------------------


def register(ipython: Any) -> None:
    """Register the ``%fluidcr`` / ``%%fluidcr`` magics on *ipython*."""
    from IPython.core.magic import Magics, cell_magic, line_magic, magics_class

    global _shell
    _shell = ipython

    @magics_class
    class FluidCRMagics(Magics):
        """Run notebook cells on the migratable FluidCR GPU worker."""

        @line_magic("fluidcr")
        def fluidcr_line(self, line: str) -> Any:
            return _run_line_command(shlex.split(line or ""))

        @cell_magic("fluidcr")
        def fluidcr_cell(self, line: str, cell: str) -> Any:
            return _run_cell(line, cell)

    ipython.register_magics(FluidCRMagics)
