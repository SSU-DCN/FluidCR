# FluidCR Notebook Checkpoint/Restore — Status & Configuration

_Last updated: 2026-08-31_

## 1. Goal

Keep a notebook's GPU training running — without losing progress or the
session — when the system needs to move it to different hardware.

## 2. Architecture

```
                      +--------------------------------+
                      |     Browser (JupyterLab UI)     |
                      |   notebook + recovery add-on    |
                      +----------------+-----------------+
                                       | run cell / show output
                                       v
                      +--------------------------------+
                      |   Jupyter Server / Gateway      |
                      +----------------+-----------------+
                                       | manages the kernel
                                       v
      +--------------------------------------------------------------+
      |                    NOTEBOOK POD (on a GPU node)                |
      |                                                                |
      |   +----------------+                  +----------------+      |
      |   | Kernel Process | <--------------> | Worker Process |      |
      |   |  (interactive, |   local channel   |  (owns the GPU,|      |
      |   | holds session) |  run code / status |   trains)     |      |
      |   +----------------+                  +--------+--------+      |
      |          |                                     |               |
      |          | keeps a record of              stopped / restarted |
      |          | what ran, to rebuild                 |             |
      |          | state after a restart                v             |
      |          |                            +----------------+      |
      |          +--------------------------> |    Launcher     |      |
      |                                       | (kills, saves,  |      |
      |                                       |  restarts the   |      |
      |                                       |  Worker Process)|      |
      |                                       +--------+--------+      |
      |                                                |               |
      |                                                v               |
      |                                       +----------------+      |
      |                                       |  Checkpoint     |      |
      |                                       |  storage        |      |
      |                                       +----------------+      |
      +--------------------------------------------------------------+
                    ^                                     |
                    | sets this up                        | save / load checkpoint
                    | when the pod is created              v
      +------------------------+          +----------------------------+
      |  FluidCR Admission     |          |  Node checkpoint mechanism  |
      |  Webhook                |          +--------------+---------------+
      +------------------------+                         |
                                                           v
                                            +----------------------------+
                                            |   Checkpoint / restore       |
                                            |   trigger — see below        |
                                            +----------------------------+
```

**Who triggers a checkpoint/restore — today vs. the target design:**

```
  TODAY (manual)
  +------------+     +-------------------------+     +----------------------+
  |  Engineer   | --> |  test script            | --> |  fluidcr-ctrl         |
  |             |     |  (run_checkpoint_test)  |     |  checkpoint / resume  |
  +------------+     |  via kubectl exec        |     +-----------+-----------+
                      +-------------------------+                 |
                                                                   v
                                                            +-------------+
                                                            |  Launcher    |
                                                            +-------------+

  PLANNED (not yet built)
  +----------------------------+                            +----------------------+
  |  FluidCR Operator           | -------------------------> |  fluidcr-ctrl         |
  |  (watches the cluster,      |   same commands, issued    |  checkpoint / resume  |
  |   decides automatically)    |   automatically             +-----------+-----------+
  +----------------------------+                                          |
                                                                           v
                                                                    +-------------+
                                                                    |  Launcher    |
                                                                    +-------------+
```

**A migration, step by step (mechanism, regardless of who/what triggers it):**

1. Something tells the Launcher to checkpoint — **today that "something" is
   an engineer running a manual test script**; the Operator that would do
   this automatically is not built yet (see Open Items).
2. The Launcher stops the Worker Process, saving its state to checkpoint
   storage. The Kernel Process keeps running, so nothing is lost while the
   Worker is away.
3. The node checkpoint mechanism freezes and saves the whole pod — the
   Kernel Process included — and moves it to the new location. The
   notebook's connection is down for as long as that takes, so the UI is
   **not** responsive during this step.
4. The Launcher starts a new Worker Process there and replays the recorded
   cell history to rebuild the Python state. The saved checkpoint (model,
   training step, random state) is loaded as that replay rebuilds the
   training objects, so the loop continues from the exact point it stopped
   instead of starting over.
5. The browser is supposed to notice the reconnect and pick the cell's live
   output back up automatically. This only has a chance of working once the
   gateway is configured not to stall that reconnection (see Configuration),
   and even then it is **not yet fully reliable** (see Open Items).

## 3. What Has Been Built

- Once a checkpoint/restore is triggered, training pauses, moves, and
  continues from the same point without any manual work in the training
  code itself.
- Notebook pods are set up for this automatically; no changes needed to
  notebook images or user code.
- Deciding *when* to trigger a migration is not automated yet — see Open
  Items.
- The notebook stays responsive and separate from the training process, so
  moving the training does not disrupt the user's session.
- Simple in-notebook commands to check status and reconnect to a training
  job at any time, even after the browser was closed.
- A browser add-on to automatically reattach to a cell's live output after
  a migration has been built, but it is **not working reliably yet** — see
  the first open item below. What blocked it turned out to be mostly
  outside the add-on itself.
- Verified on real infrastructure, not just in tests. This surfaced and
  fixed a dozen or so real bugs that only appeared under real usage, spread
  across every layer: the training payload, the pod setup, the notebook
  server and the gateway.
- One alternative technical approach was tried and dropped after testing
  showed it could not reliably survive a migration.

## 4. Open Items (for planning)

- **The Operator that would automatically decide when to migrate a
  workload is not implemented yet.** Today, every checkpoint/restore —
  including all notebook testing — is triggered manually by an engineer
  running a test script. The mechanism itself works; nothing yet decides
  on its own when to use it.
- **The browser still does not reliably resume showing a cell's live
  output after a checkpoint/restore.** Training itself recovers correctly;
  the notebook UI does not always reconnect to it on its own. The cause is
  now understood and lies mainly in the gateway: before it will serve the
  notebook's reconnection, the gateway insists on asking the kernel a
  question that a kernel busy running a cell cannot answer, and it waits out
  its full timeout before giving up. A configuration change shortens that
  wait from minutes to seconds (see Configuration) but does not remove it;
  removing it means changing which channel the gateway asks on, in a
  component outside this project.
- A safety check exists to catch a class of mistake that would silently
  break migration, but today it only warns instead of preventing it.
- Interrupting a job is now understood rather than unknown: an interrupt
  is never passed to the training process, and it takes two in quick
  succession to stop watching a job. This matters because shutting a kernel
  down delivers an interrupt, and the old behaviour silently ended the cell
  — which is enough to make the session unresumable.
- Restoring one training session into more than one notebook at the same
  time isn't supported yet.
- Several fixes from real-usage testing are working and verified but not
  yet committed, in either repository.
- Releasing updates (versioning, publishing, deployment) is still a manual
  process, with two traps that have already shipped a stale build once —
  see Configuration for the working recipe.

## 5. Configuration Guide

### A. Cluster / platform side

1. Enable checkpoint/restore injection for a namespace:
   ```
   kubectl label ns <namespace> fluidcr.dcnlab.com/injection=enabled
   ```
2. Annotate the kernel pod definition (for Enterprise Gateway, this is the
   kernel pod template, since pods are rendered by the gateway rather than
   created directly by the user):
   - `fluidcr.dcnlab.com/inject: "true"` — enable injection for this pod
   - `fluidcr.dcnlab.com/mode: "notebook"` — use notebook mode (no
     entrypoint rewriting, safe for gateway-managed pods)
   - `fluidcr.dcnlab.com/container: <name>` — only needed if the pod has
     more than one container
   - `fluidcr.dcnlab.com/notebook-autoload: "true"` — auto-load the
     integration with no notebook code required
   - `fluidcr.dcnlab.com/notebook-auto: "true"` — route ordinary cells to
     the GPU worker automatically, no special syntax needed
   - `fluidcr.dcnlab.com/checkpoint-claim: <pvc-name>` — optional; use a
     persistent volume for checkpoint storage instead of ephemeral storage
3. Shorten the gateway's kernel-info timeout. **Required** if the browser
   is expected to resume a cell's output after a restore:
   ```
   kubectl -n enterprise-gateway set env deploy/enterprise-gateway \
     EG_KERNEL_INFO_TIMEOUT=3
   ```
   Before serving a notebook's channel connection, the gateway asks the
   kernel to identify itself over the same channel that carries cell
   execution. A kernel in the middle of a training cell cannot answer until
   that cell finishes, so the gateway always waits out this timeout in full
   and only then connects. Everything the kernel prints in the meantime is
   discarded — nothing is holding it.

   Read this value as *how long the notebook stays blind after a restore*,
   not as a safety margin:

   | Value | Blackout per reconnect to a busy kernel |
   |-------|------------------------------------------|
   | 300 (default) | 5 minutes — a short run finishes unseen |
   | 30 | 30 seconds |
   | 3 | ~3 seconds, occasionally one extra retry |

   For comparison: against an idle kernel the same exchange takes well
   under a second, and restoring the pod itself takes about ten seconds.
   Note the value only takes effect for connections opened after the
   gateway restarts, and check for a duplicate entry if the variable was
   already defined in the manifest.
4. Everything else — mounting the required volumes, staging configuration
   so the notebook profile survives a restore, avoiding conflicts with an
   existing custom profile — is handled automatically by the admission
   control component. No other cluster-side steps are required.

### B. In-notebook side (only if autoload is not used)

```python
%load_ext fluidcr.notebook
%fluidcr auto on          # optional: route every cell to the GPU worker
```

Two configuration switches worth knowing:
- Safety guard level: warn (default), strict (block), or off.
- Auto-start the GPU worker as soon as the notebook loads, instead of on
  first GPU cell.

### C. Running training

```python
%%fluidcr --tag setup
model = ...; optimizer = ...

%%fluidcr --tag train
for epoch in range(EPOCHS):
    ...
```

- `%fluidcr status` — check worker/migration state at any time.
- `%%fluidcr --detach` then `%fluidcr follow <job_id>` — the recommended
  way to reliably survive a migration for long unattended runs: the job's
  output is read independently of any live connection.
- `%fluidcr vars` / `get <name>` / `replay` — inspect worker state and
  execution history for debugging.

**Interrupting.** An interrupt is never forwarded to the training process, so
Ctrl-C or the stop button can never destroy a run. A single interrupt prints
how to detach and keeps following; it takes a second one within five seconds
to actually stop watching. The asymmetry is deliberate: detaching ends the
cell's execution, and an execution that has ended cannot be resumed after a
migration — the restored kernel has nothing in flight to continue streaming
into. Since shutting a kernel down also delivers an interrupt, a single stray
one must not be able to cost the session that ability. Use `%fluidcr
interrupt` to genuinely stop the work.

### D. Optional: automatic browser recovery

A companion JupyterLab extension is meant to automatically reattach to a
cell's live output after a checkpoint/restore or a page reload, with no
notebook command needed. Real-time collaboration in the notebook server is
strongly recommended rather than strictly required: the add-on records what a
cell is running in the notebook document, and collaboration keeps that record
saved continuously, so it survives a page reload, a different browser and a
server restart. Without it the record only survives what the last save
captured. **This currently does not work reliably for the checkpoint/restore
case** (see Open Items) — for now, use
`%%fluidcr --detach` and `%fluidcr follow <job_id>` (§C) as the dependable
way to check on a job after a migration. The legacy server-side-execution
approach (mentioned in §3) should not be used for this purpose either — it
does not survive an actual migration.

### E. Operational notes

- A configuration change made after a checkpoint will not reach an
  already-restored process (its environment is fixed at checkpoint time).
  Restart the worker (`%fluidcr restart`) after such a change.
- GPU work started outside the tracked execution path cannot migrate across
  architectures; the safety guard exists to catch this early.

### F. Building and deploying the components

One of the traps below fails loudly; the other has already produced a build
that carried a new version number with the previous version's code. Treat the
verification step as part of the recipe rather than as optional.

**Payload (FluidCR itself).** Rebuild the payload image and point the
admission webhook at the new tag; the change reaches a kernel pod the next
time one is created.

**Browser add-on.** The build needs Node 20.19 or newer — older Node fails
with a version error, and the test suite separately needs Node 18 or newer or
it fails at import. Remove the staged output before building, or the packaging
step finds it already present, skips the JavaScript build entirely and ships
the previous bundle:

```
rm -rf lib tsconfig.tsbuildinfo kernel_checkpoint/labextension
python -m build
```

Then verify the artifact actually contains what you just wrote, by grepping
the built bundle for a **string of text** from the new code — never for a
function name. The production build renames every internal identifier, so a
search for a function name reports it missing from a bundle that certainly
contains it. Publishing follows with the usual upload command, and requires a
current `packaging` library: an older one rejects the metadata that current
build tools emit.

## 6. Recommended Next Steps

- Take the gateway's reconnection stall to the platform team — it is the
  outermost blocker on the notebook UX, and shortening its timeout is a
  workaround rather than a fix. Nothing else in the browser path can be
  judged until this is settled.
- Then finish the browser cell-resume work behind it. That is the remaining
  gap between "training survives a migration" and "the user actually sees
  that happen."
- Complete the Operator so migration can be triggered automatically instead
  of by a manual script — needed before this can run unattended in
  production.
- Commit the pending fixes from real-usage testing, in both repositories.
- Decide whether the safety check should block by default, not just warn.
- Scope multi-session restore with the platform team.
- Formalize the release process (versioning, publishing, deployment), with
  the build verification step built in.
