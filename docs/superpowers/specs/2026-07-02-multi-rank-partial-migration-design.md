# Multi-Rank Partial Migration (Manifest-Driven) — Design Spec

> **Status:** Approved design, not yet implemented.
> **Date:** 2026-07-02
> **Scope:** FluidCR distributed training. Generalises partial migration from a
> single target rank to an arbitrary set of target ranks, and unifies full
> checkpoint and partial migration under one command and one signal.
> **Builds on / supersedes:** the coordination mechanism of
> [2026-06-30-partial-migration-survivor-pause-design.md](2026-06-30-partial-migration-survivor-pause-design.md)
> (single-target MVP) and Phase 1 (full-job coordinated checkpoint).

---

## 1. Goal

Free **K ranks' GPUs** at once (K ≥ 1, the **targets**) while the remaining
N − K ranks (the **survivors**) keep their model and optimizer state resident in
VRAM, then resume in place. Full-job checkpoint becomes the degenerate case where
the target set is the entire world (K = N, no survivors).

The survivor pause/rebuild path, the launcher resume loop, and the rendezvous
reuse are all inherited unchanged from the single-target MVP — they already work
for any number of targets. The only substantive change is **how the set of
targets is decided**: a shared **manifest file** replaces per-rank signal
inference, which removes the timing race that made multi-target unsafe.

## 2. Why the single-target mechanism cannot scale to K > 1

The MVP decides each rank's role from that rank's own asynchronously-delivered
signal:

```python
# mode == 2 (partial)
if intent_local == 2:   # "did THIS rank receive SIGUSR2?"
    target
else:
    survivor
```

With more than one target this races: `all_reduce(MAX)` runs every step, so the
role is fixed at the first step where any rank's intent reaches it. If target A's
signal lands at step 100 but target B's lands at step 101, step 100 already
resolves the round — A exits, and **B is misclassified as a survivor and parks**.
B never reaches step 101; its late flag either does nothing or triggers a second,
spurious migration round after it unparks. The root cause is that the target set
is *emergent from signal timing* rather than *declared as shared state*.

## 3. Design: one signal + one manifest

Split the two jobs that the intent-code currently conflates:

| Job | Question | Mechanism |
|-----|----------|-----------|
| **When** to act (lockstep) + **is** anything pending | "coordinate now?" | `all_reduce(MAX)` of a 1-bit trigger flag, every step |
| **Who** is a target | "is my rank in the set?" | read a shared **manifest** file, once per round |

`all_reduce` is retained — it is the only thing that guarantees every rank acts at
the same step boundary. Without it, ranks reading the manifest independently
(NFS close-to-open visibility differs per node) would tear down NCCL at different
steps and hang the collective. `all_reduce` answers *when*; the manifest answers
*who*. Neither replaces the other.

Because full vs partial is now derived entirely from the manifest, the second
signal (SIGUSR2) and the 0/1/2 intent code are no longer needed. **One signal
(SIGUSR1) is the sole trigger**, meaning only "coordinate now — read the
manifest".

### 3.1 Per-step coordination (distributed mode only)

```
Every optimizer.step() boundary:
    pending = all_reduce(MAX, 1 if checkpoint_requested() else 0)   # 1 tiny int
    if pending == 0:  continue training
    targets = read_manifest()            # read once; default "all" if missing
    rank    = dist.get_rank()
    if rank_is_target(rank, targets):
        perform_checkpoint_and_exit()    # save -> free GPU -> exit(99)
    else:
        survivor_pause_and_rebuild()      # keep VRAM, park, rebuild NCCL+DDP
```

`all_reduce` runs every step but carries a single `int32` — effectively free. The
manifest is read from the shared PVC **only** when `pending == 1`, never per step.

### 3.2 Full is emergent, not a special case

Role is pure set membership:

```python
def rank_is_target(rank: int, targets) -> bool:
    return targets == "all" or rank in targets
```

If the target set contains every rank, no rank is a survivor, so every rank runs
`perform_checkpoint_and_exit()` — which is exactly a full-job checkpoint. There is
**no `if full: ... else: ...` branch**; full behaviour falls out of the target
set covering the whole world.

Consequently `--rank all` and `--rank 0,1,2,3` (on a 4-rank job) converge to the
same behaviour with no explicit equality check. Where code genuinely needs to
*label* a round as full (logging, the rank-0 rendezvous rule in §7), it is a cheap
local computation using `dist.get_world_size()`:

```python
def is_full(targets, world_size: int) -> bool:
    if targets == "all":
        return True
    return set(map(int, targets)) >= set(range(world_size))
```

## 4. The manifest

- **Location:** `<BASE_DIR>/migration-manifest.json`, where `BASE_DIR` is the
  shared PVC root (`FLUIDCR_CHECKPOINT_DIR`, default `/checkpoint`) — the common
  parent of the per-rank `rankN/` directories. Both `fluidcr/ctrl.py` (writer) and
  the worker (reader) resolve it the same way via a shared helper.
- **Format:** `{"targets": "all"}` or `{"targets": [1, 2, 3]}`. The `"all"`
  sentinel lets `ctrl` write it without knowing the world size.
- **Write:** atomic — write a temp file in the same directory, then `os.replace`.
  Written by `ctrl` **before** it sends the trigger signal, so the manifest is
  visible to every rank by the time the trigger propagates (≥ 1 step later).
- **Read:** by each rank exactly once, when `pending == 1`. Ranks outside
  `[0, world_size)` in the list are ignored (defensive against typos).
- **Missing manifest:** treated as `"all"` (full) — a bare trigger with no
  manifest degrades to a full checkpoint, the safe default.
- **Empty list (`{"targets": []}`):** no-op with a warning; `ctrl` rejects an
  empty `--rank` up front so this should not occur.
- **Cleanup:** `resume --all` removes the manifest alongside `lock`/`pause-lock`.
  Each `checkpoint --rank` overwrites it atomically, so a stale manifest from a
  prior round cannot leak into a new one.

## 5. Control surface (`fluidcr/ctrl.py`)

Unify everything under `checkpoint --rank`; drop the separate `migrate`
subcommand and the `checkpoint --all` flag.

- **`checkpoint --rank <spec>`** where `<spec>` is `all` or a comma list
  (`1,2,3`):
  - `all` → write `{"targets": "all"}`, then send **SIGUSR1** to the local GPU
    worker(s).
  - list → write `{"targets": [ints]}`, then send **SIGUSR1** to the local GPU
    worker(s).
  - The signal is only a trigger; it may be sent from **any one pod** — the
    `all_reduce(MAX)` propagates "pending" to the whole world, and the manifest
    (not the signal) decides roles. The pod you `kubectl exec` into need not be a
    target.
  - If any listed rank is `0` **and** the round is partial (not all ranks), print
    a warning to resume rank 0 first (§7).
- **`resume --all`** — unchanged externally, now also removes the manifest.
- **`migrate` subcommand, `checkpoint --all` flag, `POST /migrate`, SIGUSR2** —
  **removed**. `POST /checkpoint` gains an optional `ranks` field mirroring
  `--rank` (default `"all"`).
- **`checkpoint --pid <PIDs>`** — retained as a low-level escape hatch; with no
  manifest it degrades to full, consistent with §4.

## 6. Worker-side changes

- `fluidcr/__init__.py`: collapse to a **single trigger flag**. Keep
  `_checkpoint_requested` / `request_checkpoint()` / `checkpoint_requested()` as
  the SIGUSR1-set trigger. Remove `_migrate_requested`, `request_migrate`,
  `migrate_requested`, `local_migration_intent`, `clear_migration_flags`'s
  migrate half, and the `_sigusr2_handler` + its registration.
- `fluidcr/backends/pytorch.py`: rewrite `_maybe_coordinated_checkpoint` per §3.1
  using the existing `_coordinate_checkpoint_request` (bool `all_reduce(MAX)`) as
  the trigger; remove `_coordinate_migration_mode` and the intent-code branch;
  drop the SIGUSR2 re-registration in `_apply_patches`. Role divergence reads the
  manifest and calls `perform_checkpoint_and_exit` (target/full) or
  `survivor_pause_and_rebuild` (survivor).
- `fluidcr/distributed.py`: add manifest helpers — `_manifest_path()`,
  `read_migration_targets()` (returns `"all"` | `list[int]`, `"all"` on missing),
  `rank_is_target(rank, targets)`, `is_full(targets, world_size)`. The
  pause/park/rebuild code (`survivor_pause_and_rebuild`, pause-lock helpers,
  `rebuild_tracked_ddp`, rendezvous) is **unchanged** — it already handles K
  targets.

## 7. Rendezvous (generation-scoped)

The pod is never recreated, so `master-svc` stays valid and `init_process_group`
re-forms the world at the same address with the unchanged `WORLD_SIZE = N`.

- Targets not including rank 0: rank 0 keeps hosting the c10d TCPStore throughout.
- Rank 0 among the targets (or rank 0 a survivor that re-inits): resume rank 0
  first, or rely on TCPStore client connect-retry. `ctrl` prints the reminder when
  rank 0 is a partial target.

This is orthogonal to K: freeing several ranks keeps `WORLD_SIZE` fixed (targets
respawn in place), so it is **not** elastic world-size.

**The address staying valid is not sufficient — the key namespace must change.**
The MVP assumed re-init simply "blocks until all N ranks rejoin". It does not:

- `rendezvous._create_c10d_store` builds rank-0's `TCPStore` with
  `multi_tenant=True`, so `destroy_process_group()` + re-init hands back the *same*
  server, with every key from the previous round still set.
- `destroy_process_group()` resets `_world.group_count = 0`, so the rebuilt default
  PG gets the same `PrefixStore` name as the first one.
- `ProcessGroupNCCL`'s `ncclCommCounter_` restarts at 0, so the key holding the
  `ncclUniqueId` is byte-identical to the previous round's.

`broadcastUniqueNCCLID` therefore finds the key already populated and `get()`
returns the **stale** ID instead of blocking. A non-root survivor bootstraps against
the root's already-destroyed socket and dies with
`socketPollConnect: ... Connection refused` → `ncclRemoteError`. The root is
unaffected because it *writes* that key, so the failure presents as "only rank N is
broken" — and a target that happens to arrive after the root republished the key
succeeds, making it look intermittent.

Fix: a shared monotonic **generation** at `<base>/migration-generation`, advanced by
`ctrl` once per round *before* the manifest is written. Every rank derives its store
as `PrefixStore("default_pg", PrefixStore(f"fluidcr-gen{N}", <TCPStore>))`, so each
round gets a virgin namespace and `get()` blocks as the protocol assumes. Survivors
apply it in `_reinit_process_group`; restored targets get it from a patch on
`torch.distributed.init_process_group` (they call it themselves, from a fresh
process, and must land on the same namespace).

`N` is seeded from the wall clock (`max(previous + 1, int(time.time()))`), not
counted 1, 2, 3. A small counter is unsafe against losing the file: wiping the PVC
while rank 0 keeps running restarts it at 1, and rank-0's live store server still
holds generation 1's keys. Rounds are seconds-to-minutes apart, so a clock seed
clears every namespace an earlier round used. `fluidcr-ctrl resume --all` also leaves
the file alone.

### 7.1 Why rank 0 as a *target* is the safe case

Counter-intuitively, migrating rank 0 is safer than migrating anyone else:

- Rank-0 a **target**: its worker exits, so the TCPStore server it hosted dies with
  it. The restored worker starts a brand-new, *empty* server — no stale keys can
  exist, independent of the generation scoping. Survivors are parked on `pause-lock`
  (a file on the PVC), not blocked inside the store, and only re-init after the
  operator removes the pause-locks, by which point rank 0 is back. Out of order is
  still fine: a TCPStore *client* retries while the server is absent.
- Rank-0 a **survivor**: its store server survives `destroy_process_group()` and
  keeps every previous key. This is the case that needs §7's generation scoping, and
  the one that produced the `Connection refused` failure.

So the store host dying is a feature of this flow, not a hazard. What is still
unhandled is a target set that includes rank 0 *and* expects survivors to re-init
before rank 0 is restored for longer than the store client's retry budget.

## 8. Manual operator flow

```
# Free ranks 1 and 2 (survivors 0,3 hold VRAM). Run from ANY pod.
kubectl exec -n fluidcr-demo <any-pod> -- fluidcr-ctrl checkpoint --rank 1,2
#   ranks 1,2: save .pt, free VRAM, exit(99); launchers wait at lock
#   ranks 0,3: barrier, destroy NCCL, KEEP VRAM, park at pause-lock

# (ranks 1,2 GPUs are now free.)

# Resume: if rank 0 were a target, resume it FIRST. Here it is a survivor.
for r in 1 2 0 3; do
  POD=$(kubectl get pod -n fluidcr-demo -l fluidcr-rank=$r -o jsonpath='{.items[0].metadata.name}')
  kubectl exec -n fluidcr-demo "$POD" -- fluidcr-ctrl resume --all   # removes lock/pause-lock/manifest
done

# Full checkpoint (everyone exits) is the same command with the whole world:
kubectl exec -n fluidcr-demo <any-pod> -- fluidcr-ctrl checkpoint --rank all
```

## 9. File change inventory

| File | Change |
|------|--------|
| `fluidcr/__init__.py` | Collapse to single trigger flag; remove SIGUSR2 handler + migrate flag/accessors |
| `fluidcr/backends/pytorch.py` | Rewrite `_maybe_coordinated_checkpoint` (§3.1); remove `_coordinate_migration_mode` and SIGUSR2 re-registration |
| `fluidcr/distributed.py` | Add manifest helpers (`_manifest_path`, `read_migration_targets`, `rank_is_target`, `is_full`); pause/rebuild unchanged |
| `fluidcr/ctrl.py` | `checkpoint --rank <all\|list>` writes manifest + SIGUSR1; remove `migrate`/`--all`; `resume --all` removes manifest; `POST /checkpoint` gains `ranks` |
| `tests/test_partial_migration.py` | Replace intent-code/SIGUSR2 tests with manifest + membership tests (§11) |
| `tests/test_coordinated_checkpoint.py` | Update to the single-trigger + `--rank all` full path |
| `launcher.py` | none (existing resume-respawn loop reused) |

## 10. Backward compatibility

This intentionally chooses the cleaner single-mechanism design over preserving the
two-signal MVP internals (the user accepted the larger Phase 1 touch). Externally:

- Full checkpoint is preserved via `checkpoint --rank all` and the missing-manifest
  default; a bare trigger still means "everyone checkpoints".
- The single-target MVP behaviour is subsumed by `checkpoint --rank <one-rank>`.
- Removed: `migrate` subcommand, `checkpoint --all` flag, SIGUSR2. Any scripts or
  tests using them must move to `--rank`.

## 11. Testing strategy

**Unit (gloo / CPU + filesystem, `tests/test_partial_migration.py`):**
- Manifest round-trip: atomic write, parse `"all"` and `[ints]`, missing → `"all"`,
  out-of-range ranks filtered, empty list is a no-op.
- `rank_is_target`: membership for list and `"all"`; `is_full` returns True for both
  `"all"` and an explicit full enumeration on a given world size.
- Trigger coordination (multi-rank gloo): one signalled rank makes every rank see
  `pending == 1` via `all_reduce(MAX)`.
- Role divergence (4 ranks gloo): manifest `[1,2]` → ranks 1,2 take the target path,
  ranks 0,3 the survivor path.
- DDP rebuild-in-place and pause-lock lifecycle: unchanged from the MVP tests.
- `resume --all` removes `lock`, `pause-lock`, and the manifest.

**Integration (real cluster, manual, per §8):**
- N ≥ 4 DDP job. `checkpoint --rank 1,2` → ranks 1,2 GPUs free, survivors 0,3 hold
  VRAM (a VRAM sentinel persists — not reloaded from disk). Resume → loss continuous.
- Repeat with a target set that includes rank 0 to exercise §7.
- `checkpoint --rank all` reproduces the full-job checkpoint.

## 12. Non-goals (unchanged from the MVP)

- Pod recreation / migration to a different node; CRIU.
- Elastic world-size (targets respawn in place; `WORLD_SIZE` stays N).
- FSDP / ZeRO-3; non-PyTorch backends.
- Automatic migration policy / coordinator CLI (still manual).
- Replaying an explicit `process_group=` passed to DDP (MVP rebinds to the new
  default PG).
