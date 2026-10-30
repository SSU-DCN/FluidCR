"""
fluidcr._gpu -- Which processes in this container still hold the GPU.

A CRIU dump of the container restores only if no dumped process holds an NVIDIA
device file or HAMi's shared region: the region's path carries the pod UID, and
the restored pod has another one. Only descendants of PID 1 are dumped; a
``kubectl exec`` session has PPID 0 and is left out, so it never counts.

Pure ``/proc`` reads, no external tools.
"""

import os
from typing import Dict, Iterable, List, Optional, Tuple

# HAMi's shared region lives under /usr/local/vgpu/containers/<pod uid>_<container>/.
_HAMI_MARKER = "/vgpu/"


def _ppid(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/stat") as f:
            stat = f.read()
        return int(stat[stat.rindex(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def process_table() -> Dict[int, int]:
    """``{pid: ppid}`` for every process visible in this PID namespace."""
    table: Dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            ppid = _ppid(int(entry))
            if ppid is not None:
                table[int(entry)] = ppid
    return table


def descendants(root: int, table: Optional[Dict[int, int]] = None) -> List[int]:
    """Every process below *root*, children before grandchildren."""
    table = process_table() if table is None else table
    children: Dict[int, List[int]] = {}
    for pid, ppid in table.items():
        children.setdefault(ppid, []).append(pid)
    found: List[int] = []
    queue = list(children.get(root, []))
    while queue:
        pid = queue.pop(0)
        found.append(pid)
        queue.extend(children.get(pid, []))
    return found


def in_dumped_tree(pid: int, table: Dict[int, int]) -> bool:
    """True when *pid* descends from PID 1, i.e. CRIU dumps it with the container."""
    seen = set()
    while pid not in seen:
        if pid == 1:
            return True
        seen.add(pid)
        ppid = table.get(pid)
        if not ppid:
            return False
        pid = ppid
    return False


def holds_gpu(pid: int) -> bool:
    """True when *pid* has an NVIDIA device file or HAMi's shared region open."""
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        return False
    for fd in fds:
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if target.startswith("/dev/nvidia") or _HAMI_MARKER in target:
            return True
    return False


def command_line(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:120]
    except OSError:
        return "?"


def gpu_holders(exclude: Iterable[int] = (), table: Optional[Dict[int, int]] = None) -> List[Tuple[int, str]]:
    """``(pid, command line)`` of every dumped process holding the GPU, minus *exclude*."""
    table = process_table() if table is None else table
    skip = set(exclude)
    return [
        (pid, command_line(pid))
        for pid in sorted(table)
        if pid not in skip and in_dumped_tree(pid, table) and holds_gpu(pid)
    ]


def describe(holders: List[Tuple[int, str]]) -> str:
    """``PID 112 (python x.py), PID 130 (...)`` for messages."""
    return ", ".join(f"PID {pid} ({cmd})" for pid, cmd in holders)
