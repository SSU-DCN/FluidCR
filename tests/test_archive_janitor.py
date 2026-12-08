"""Test the retention policy of the CRIU archive janitor.

The archives are large (~0.6 GB per rank per round) and nothing else deletes them,
so the policy has to be both effective and cautious: the newest archive of every
rank is what a TrainingRestore consumes, and deleting it would turn a recoverable
round into a lost one.

The selection logic is a pure function, so these tests never touch a real
/var/lib/kubelet.

    pytest tests/test_archive_janitor.py
"""

import os
import sys
import time

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "deploy",
        "archive-janitor",
    ),
)

import archive_janitor as janitor  # noqa: E402

GB = 1024**3
HOUR = 3600.0
NOW = 1_800_000_000.0


def archive(pod: str, container: str, age_hours: float, size: int = GB // 2, rank_ns: str = "fluidcr-demo"):
    """One archive named the way the kubelet checkpoint API names them."""
    stamp = int(NOW - age_hours * HOUR)
    name = f"checkpoint-{pod}_{rank_ns}-{container}-{stamp}.tar"
    return janitor.Archive(
        path=f"/var/lib/kubelet/checkpoints/{name}",
        mtime=NOW - age_hours * HOUR,
        size=size,
        group=janitor.archive_group(name),
    )


def names(archives):
    return sorted(a.name for a in archives)


def test_group_key_is_per_pod_and_container():
    a = archive("fluidcr-ddp-rank1-0", "trainer", 1)
    b = archive("fluidcr-ddp-rank2-0", "trainer", 1)
    c = archive("fluidcr-ddp-rank1-0", "sidecar", 1)

    assert a.group != b.group
    assert a.group != c.group
    assert a.group == archive("fluidcr-ddp-rank1-0", "trainer", 99).group


def test_unparseable_name_groups_by_itself():
    # Conservative on a naming change: each odd file is its own group, so the
    # "keep the newest per group" rule protects it instead of deleting it.
    assert janitor.archive_group("something-else.tar") == "something-else.tar"


def test_nothing_deleted_when_everything_is_fresh():
    archives = [archive("rank1-0", "trainer", 1), archive("rank2-0", "trainer", 2)]

    assert janitor.select_deletions(archives, ttl_seconds=24 * HOUR, keep=1, now=NOW) == []


# The newest archive of a rank is the one a restore would use.
def test_newest_per_rank_survives_any_age():
    archives = [archive("rank1-0", "trainer", 500), archive("rank2-0", "trainer", 900)]

    assert janitor.select_deletions(archives, ttl_seconds=1 * HOUR, keep=1, now=NOW) == []


def test_older_rounds_of_the_same_rank_are_removed():
    newest = archive("rank1-0", "trainer", 1)
    older = archive("rank1-0", "trainer", 30)
    oldest = archive("rank1-0", "trainer", 100)

    doomed = janitor.select_deletions([newest, older, oldest], ttl_seconds=24 * HOUR, keep=1, now=NOW)

    assert names(doomed) == names([older, oldest])


def test_ttl_protects_recent_extra_rounds():
    # Three rounds within the TTL: only the protected one is guaranteed, but none
    # is old enough to remove yet.
    archives = [archive("rank1-0", "trainer", h) for h in (1, 3, 5)]

    assert janitor.select_deletions(archives, ttl_seconds=24 * HOUR, keep=1, now=NOW) == []


def test_keep_more_than_one_generation():
    a1, a2, a3 = (archive("rank1-0", "trainer", h) for h in (10, 40, 80))

    doomed = janitor.select_deletions([a1, a2, a3], ttl_seconds=24 * HOUR, keep=2, now=NOW)

    assert names(doomed) == names([a3])


def test_keep_zero_lets_the_ttl_take_everything():
    archives = [archive("rank1-0", "trainer", 100), archive("rank2-0", "trainer", 100)]

    doomed = janitor.select_deletions(archives, ttl_seconds=24 * HOUR, keep=0, now=NOW)

    assert len(doomed) == 2


def test_retention_is_per_rank_not_per_directory():
    # Two ranks, two rounds each. Keeping "the newest 2 files" would keep both of
    # rank 1 and none of rank 2; per-rank keeps one of each.
    r1_new, r1_old = archive("rank1-0", "trainer", 1), archive("rank1-0", "trainer", 200)
    r2_new, r2_old = archive("rank2-0", "trainer", 2), archive("rank2-0", "trainer", 300)

    doomed = janitor.select_deletions(
        [r1_new, r1_old, r2_new, r2_old], ttl_seconds=24 * HOUR, keep=1, now=NOW
    )

    assert names(doomed) == names([r1_old, r2_old])


def test_deletions_are_ordered_oldest_first():
    archives = [archive("rank1-0", "trainer", h) for h in (1, 50, 300, 100)]

    doomed = janitor.select_deletions(archives, ttl_seconds=24 * HOUR, keep=1, now=NOW)

    assert [a.mtime for a in doomed] == sorted(a.mtime for a in doomed)


# ---------------------------------------------------------------------------
# Size cap -- for when archives accumulate faster than the TTL retires them
# ---------------------------------------------------------------------------


def test_size_cap_trims_the_oldest_survivors():
    # Four fresh rounds of one rank, 1 GB each, cap 2 GB. The TTL protects them
    # all, so only the cap forces deletions: the newest is protected, and the two
    # oldest go to bring the total to 2 GB.
    archives = [archive("rank1-0", "trainer", h, size=GB) for h in (1, 2, 3, 4)]

    doomed = janitor.select_deletions(
        archives, ttl_seconds=24 * HOUR, keep=1, max_total_bytes=2 * GB, now=NOW
    )

    assert names(doomed) == names([archive("rank1-0", "trainer", 4, size=GB), archive("rank1-0", "trainer", 3, size=GB)])


def test_size_cap_never_takes_the_protected_archive():
    # One rank, one archive, far over the cap: there is nothing safe to delete.
    archives = [archive("rank1-0", "trainer", 1, size=10 * GB)]

    assert janitor.select_deletions(
        archives, ttl_seconds=1 * HOUR, keep=1, max_total_bytes=GB, now=NOW
    ) == []


def test_size_cap_satisfied_needs_no_deletion():
    archives = [archive("rank1-0", "trainer", h, size=GB) for h in (1, 2)]

    assert janitor.select_deletions(
        archives, ttl_seconds=24 * HOUR, keep=1, max_total_bytes=100 * GB, now=NOW
    ) == []


def test_ttl_and_cap_do_not_double_count():
    aged = archive("rank1-0", "trainer", 100, size=GB)
    fresh_extra = archive("rank1-0", "trainer", 2, size=GB)
    newest = archive("rank1-0", "trainer", 1, size=GB)

    doomed = janitor.select_deletions(
        [newest, fresh_extra, aged], ttl_seconds=24 * HOUR, keep=1, max_total_bytes=2 * GB, now=NOW
    )

    # The aged one alone brings 3 GB down to 2 GB, so the fresh extra survives.
    assert names(doomed) == names([aged])


# ---------------------------------------------------------------------------
# Filesystem-facing halves
# ---------------------------------------------------------------------------


def test_scan_reads_sizes_and_ignores_other_files(tmp_path):
    (tmp_path / "checkpoint-rank1-0_fluidcr-demo-trainer-1786.tar").write_bytes(b"x" * 10)
    (tmp_path / "notes.txt").write_text("not an archive")
    (tmp_path / "subdir.tar").mkdir()

    found = janitor.scan(str(tmp_path))

    assert [a.name for a in found] == ["checkpoint-rank1-0_fluidcr-demo-trainer-1786.tar"]
    assert found[0].size == 10


def test_scan_missing_directory_is_not_fatal(tmp_path):
    assert janitor.scan(str(tmp_path / "nope")) == []


def test_sweep_dry_run_deletes_nothing(tmp_path):
    old = tmp_path / "checkpoint-rank1-0_fluidcr-demo-trainer-1.tar"
    older = tmp_path / "checkpoint-rank1-0_fluidcr-demo-trainer-2.tar"
    for path, age_h in ((old, 100), (older, 200)):
        path.write_bytes(b"x")
        stamp = time.time() - age_h * HOUR
        os.utime(path, (stamp, stamp))

    removed = janitor.sweep(str(tmp_path), ttl_seconds=24 * HOUR, keep=1, max_total_bytes=None, dry_run=True)

    assert removed == 1
    assert old.exists() and older.exists()


def test_sweep_removes_the_expired_archive(tmp_path):
    newest = tmp_path / "checkpoint-rank1-0_fluidcr-demo-trainer-1.tar"
    expired = tmp_path / "checkpoint-rank1-0_fluidcr-demo-trainer-2.tar"
    newest.write_bytes(b"x")
    expired.write_bytes(b"x")
    stamp = time.time() - 200 * HOUR
    os.utime(expired, (stamp, stamp))

    removed = janitor.sweep(str(tmp_path), ttl_seconds=24 * HOUR, keep=1, max_total_bytes=None, dry_run=False)

    assert removed == 1
    assert newest.exists()
    assert not expired.exists()


def test_cli_defaults_are_conservative():
    args = janitor.build_parser().parse_args([])

    assert args.keep >= 1
    assert args.ttl_hours >= 24
    assert args.max_total_gb == 0
