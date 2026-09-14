#!/usr/bin/env python3
"""Retention for kubelet CRIU checkpoint archives.

Every TrainingCheckpoint round writes one archive per rank into
``/var/lib/kubelet/checkpoints`` on the node that ran the pod -- around 0.6 GB per
rank for the DDP example. Nothing ever removes them: the kubelet checkpoint API
has no delete verb, so the operator cannot clean up after itself even in
principle, and a few days of migrations fill the disk that also holds every image
and container on the node.

Hence a node-local janitor. It is deliberately a separate, unprivileged-as-
possible DaemonSet rather than part of the operator, because deleting files under
/var/lib/kubelet needs host filesystem access that an operator has no business
holding.

WHAT IT KEEPS

  * The newest ``--keep`` archives of each (pod, container). The most recent
    archive is the one a TrainingRestore would consume, so it is never a
    deletion candidate.
  * Anything younger than ``--ttl-hours``.

Everything else goes, oldest first, and if the directory is still over
``--max-total-gb`` the oldest remaining candidates go too.

    # what would be deleted, without deleting it
    ./archive_janitor.py --dry-run

    # one pass
    ./archive_janitor.py --ttl-hours 24 --keep 1 --max-total-gb 20

    # loop, for the DaemonSet
    ./archive_janitor.py --interval-seconds 3600
"""

import argparse
import os
import re
import sys
import time
from typing import Dict, List, NamedTuple, Optional, Sequence

DEFAULT_DIR = "/var/lib/kubelet/checkpoints"

# checkpoint-<pod>_<namespace>-<container>-<timestamp>.tar, as produced by the
# kubelet checkpoint API. Anything unparseable is grouped by its own file name,
# which makes the janitor conservative rather than wrong on a naming change.
_NAME_RE = re.compile(r"^checkpoint-(?P<pod>.+)_(?P<namespace>[^-]+)-(?P<container>.+)-(?P<stamp>[^-]+)\.tar$")


class Archive(NamedTuple):
    """One archive file on disk."""

    path: str
    mtime: float
    size: int
    # group is the (pod, container) an archive belongs to, so retention is
    # per-rank: keeping "the newest 2 files in the directory" would keep two
    # archives of one rank and none of the others.
    group: str

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


def archive_group(name: str) -> str:
    """Group key for an archive file name."""
    m = _NAME_RE.match(name)
    if not m:
        return name
    return f"{m.group('namespace')}/{m.group('pod')}/{m.group('container')}"


def scan(directory: str) -> List[Archive]:
    """List every ``.tar`` archive in *directory*, newest first."""
    out: List[Archive] = []
    try:
        names = os.listdir(directory)
    except OSError as exc:
        print(f"archive-janitor: cannot list {directory}: {exc}", file=sys.stderr)
        return out
    for name in names:
        if not name.endswith(".tar"):
            continue
        path = os.path.join(directory, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        if not os.path.isfile(path):
            continue
        out.append(Archive(path=path, mtime=st.st_mtime, size=st.st_size, group=archive_group(name)))
    return sorted(out, key=lambda a: a.mtime, reverse=True)


def select_deletions(
    archives: Sequence[Archive],
    ttl_seconds: float,
    keep: int,
    max_total_bytes: Optional[int] = None,
    now: Optional[float] = None,
) -> List[Archive]:
    """Decide which archives to delete. Pure: no filesystem access.

    Protected first, then aged out, then trimmed to the size cap:

      1. The newest *keep* archives of each group are never returned, whatever
         their age. That is what a restore of that rank would use.
      2. Of the rest, everything older than *ttl_seconds* is returned.
      3. If the total size of what remains still exceeds *max_total_bytes*, the
         oldest unprotected archives are added until it fits.
    """
    now = time.time() if now is None else now

    per_group: Dict[str, List[Archive]] = {}
    for a in archives:
        per_group.setdefault(a.group, []).append(a)

    protected = set()
    for group in per_group.values():
        for a in sorted(group, key=lambda x: x.mtime, reverse=True)[: max(0, keep)]:
            protected.add(a.path)

    candidates = [a for a in archives if a.path not in protected]
    doomed = {a.path: a for a in candidates if now - a.mtime > ttl_seconds}

    if max_total_bytes is not None:
        remaining = sum(a.size for a in archives if a.path not in doomed)
        # Oldest first: an archive that survived the TTL is still the least
        # valuable thing to drop when the cap is what forces the deletion.
        for a in sorted(candidates, key=lambda x: x.mtime):
            if remaining <= max_total_bytes:
                break
            if a.path in doomed:
                continue
            doomed[a.path] = a
            remaining -= a.size

    return sorted(doomed.values(), key=lambda a: a.mtime)


def human(size: float) -> str:
    """Render a byte count compactly."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024 or unit == "TiB":
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TiB"


def sweep(
    directory: str,
    ttl_seconds: float,
    keep: int,
    max_total_bytes: Optional[int],
    dry_run: bool,
) -> int:
    """Run one pass. Returns the number of archives deleted (or that would be)."""
    archives = scan(directory)
    total = sum(a.size for a in archives)
    doomed = select_deletions(archives, ttl_seconds, keep, max_total_bytes)
    freed = sum(a.size for a in doomed)
    print(
        f"archive-janitor: {len(archives)} archive(s), {human(total)} in {directory}; "
        f"{len(doomed)} to remove, {human(freed)} to reclaim"
        + (" (dry run)" if dry_run else "")
    )
    removed = 0
    for a in doomed:
        age_h = (time.time() - a.mtime) / 3600
        if dry_run:
            print(f"archive-janitor: would remove {a.name} ({human(a.size)}, {age_h:.1f}h old)")
            removed += 1
            continue
        try:
            os.remove(a.path)
        except OSError as exc:
            print(f"archive-janitor: cannot remove {a.path}: {exc}", file=sys.stderr)
            continue
        print(f"archive-janitor: removed {a.name} ({human(a.size)}, {age_h:.1f}h old)")
        removed += 1
    return removed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", default=os.environ.get("ARCHIVE_DIR", DEFAULT_DIR))
    p.add_argument(
        "--ttl-hours",
        type=float,
        default=float(os.environ.get("ARCHIVE_TTL_HOURS", "24")),
        help="delete unprotected archives older than this (default 24)",
    )
    p.add_argument(
        "--keep",
        type=int,
        default=int(os.environ.get("ARCHIVE_KEEP", "1")),
        help="archives to keep per pod+container regardless of age (default 1)",
    )
    p.add_argument(
        "--max-total-gb",
        type=float,
        default=float(os.environ.get("ARCHIVE_MAX_TOTAL_GB", "0")),
        help="also trim oldest archives while the directory exceeds this (0 = no cap)",
    )
    p.add_argument("--dry-run", action="store_true", default=_env_flag("ARCHIVE_DRY_RUN"))
    p.add_argument(
        "--interval-seconds",
        type=float,
        default=float(os.environ.get("ARCHIVE_INTERVAL_SECONDS", "0")),
        help="repeat forever with this pause between passes (0 = one pass)",
    )
    return p


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cap = int(args.max_total_gb * 1024**3) if args.max_total_gb > 0 else None
    while True:
        sweep(args.dir, args.ttl_hours * 3600, args.keep, cap, args.dry_run)
        if args.interval_seconds <= 0:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    sys.exit(main())
