# FluidCR with Hugging Face Transformers

FluidCR checkpoints and resumes a `transformers` finetune without changes to
the training script. A plain Trainer script, started as

```bash
fluidcr-launcher python train.py
```

saves on request at the next optimizer step, parks for a CRIU container
checkpoint, and continues after restore from the same step, epoch and batch,
with the optimizer, LR scheduler, AMP loss scaler, RNG states and `TrainerState`.

Verified against transformers 5.14.1, torch 2.10.0+cu128, accelerate 1.14.0.

## Examples

| Directory | Job | Launch |
|---|---|---|
| `local/` | One round on a single machine, no cluster | `./local/migrate.sh` |
| `single-training/` | Qwen2.5-0.5B on 1 V100 (gpu-1), bf16, full finetune | `fluidcr-launcher python train.py` |
| `lora-training/` | The same model as a LoRA adapter | `fluidcr-launcher python train.py` with `LORA=1` |
| `checkpoint-restore.sh` | One park, CRIU dump, restore and resume round with a step check | see [Running](#running) |

All three run the same script, `local/train.py` (copied into each
`training-script.yaml`): a causal-LM finetune on synthetic token blocks, so no
dataset is downloaded. It holds no FluidCR code. Settings, as pod env vars:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen2.5-0.5B` | Model to finetune; empty builds a small randomly initialised one for a cluster with no hub access |
| `MAX_STEPS` | `120` | Optimizer steps; `0` uses `EPOCHS` instead |
| `PRECISION` | `bf16` | `bf16`, `fp16` or `fp32` |
| `LORA` | `0` | `1` trains a LoRA adapter instead of the whole model |
| `BATCH`, `GRAD_ACCUM`, `SEQ_LEN`, `EPOCHS`, `STEP_DELAY` | | Size and pace of the run |

## Running

### On one machine

```bash
cd examples/fluidcr-huggingface/local
./migrate.sh                 # Qwen2.5-0.5B, bf16, request a checkpoint at step 30
LORA=1 ./migrate.sh          # LoRA: a far smaller checkpoint
PRECISION=fp16 ./migrate.sh
MODEL_ID= ./migrate.sh       # no hub access: a small local model
```

It runs the training in the GPU image, asks for a checkpoint with
`fluidcr-ctrl checkpoint --rank all --wait`, then removes the launcher's lock --
which is what a controller does after a CRIU dump and restore -- and prints what
the resumed run reports.

### On the cluster

```bash
cd examples/fluidcr-huggingface
kubectl apply -f single-training/          # claim templates, script, pod

# Park only: the Worker saves at the next optimizer step, the launcher waits
kubectl exec -n fluidcr-demo fluidcr-hf-single -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo fluidcr-hf-single -- fluidcr-ctrl status
kubectl exec -n fluidcr-demo fluidcr-hf-single -- fluidcr-ctrl resume --all

# Full round with a CRIU dump, restored on the same node
./checkpoint-restore.sh single-training/training-pod.yaml
./checkpoint-restore.sh lora-training/training-pod.yaml

# Restored on gpu-3 (RTX 5090) instead of gpu-1 (V100); the image carries both
# sm_70 and sm_120 kernels, so one archive runs on either
DEST=gpu-3:fluidcr-hf-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
```

### Requirements

- The patched CRIU and CRI-O of the main [README](../../README.md), the HAMi DRA
  driver, and the `fluidcr-demo` namespace with the RWX claim
  `fluidcr-checkpoint-shared`.
- The fluidcr wheel staged at `/checkpoint/fluidcr-huggingface/dist/` on that
  claim; the pods install it at start.
- Hub access, or `MODEL_ID=""`. The model is cached on the shared claim
  (`HF_HOME`), so it is downloaded once and reused by every restore.
- The AVX2 cap (`GLIBC_TUNABLES` and friends) is set in the manifests, so an
  archive taken on gpu-1 restores on gpu-3.

## What a resumed run reports

```
[FluidCR] Restored model[0] (Qwen2ForCausalLM)
[FluidCR] Restored optimizer[0] (AdamW)
[FluidCR] Resuming from epoch 0 (step 66/240)
[FluidCR] Restored LambdaLR at last_epoch=33
[FluidCR] Restored Trainer state.global_step = 33
[FluidCR] Restored TrainerState (global_step=33, 32 log entries)
[FluidCR] Resuming dataloader (iter) -- skipping 66 batches.
done | final step 60 | final epoch 0.5
```

## What this is verified to do

Each of these was measured by running the same finetune twice -- once
uninterrupted, once checkpointed at step 30 and resumed -- and comparing the
learning rate, loss, grad scale and a checksum over every parameter at each
step. On Qwen2.5-0.5B the resumed run matches the uninterrupted one exactly:

| Scenario | Weights differ | Max abs loss difference | LR mismatch | Reported epoch |
|---|---|---|---|---|
| Plain PyTorch loop, cosine schedule | n/a | 0 | 0/60 | n/a |
| Trainer, bf16 | 0/60 | 0 | 0/60 | 0.500 vs 0.500 |
| Trainer, fp16 | 0/60 | 0 | 0/60 | 0.500 vs 0.500 |
| Trainer, LoRA | 0/60 | 0 | 0/60 | 0.500 vs 0.500 |
| Trainer, 3 epochs | 0/60 | 0 | 0/60 | 3.000 vs 3.000 |

What that covers:

- **LR scheduler.** Its `state_dict` is in the checkpoint. Before this it was
  not saved at all, and a plain PyTorch loop restarted its cosine schedule from
  warmup: 6.3x too low at the first step after a restore, 32x too high by step
  55, and the run ended at 65% of peak LR instead of annealing to zero.
- **AMP grad scaler.** Also in the checkpoint. fp16 used to restart at
  `init_scale` and overflow its way back down, losing updates each time.
- **Data position.** Counted as the DataLoader hands batches out, rather than
  derived from `optimizer_steps * gradient_accumulation_steps` -- which is
  wrong whenever an update did not consume exactly that many batches, as when
  the fp16 scaler skips one.
- **`TrainerState`.** Step, epoch, loss history, best metric and the running
  loss denominator. The loss curve continues instead of restarting empty.
- **Where a checkpoint may be taken.** The step is held open from before the
  optimizer step to the end of its bookkeeping, so a request arriving in
  between is served once the step is fully recorded -- 0.79 ms later on this
  model, not a step later. Measured before the fix: a randomly timed request
  landed in that window 5 times in 80.
- **LoRA.** The adapter alone is saved, not the frozen base model it sits on.
  On Qwen2.5-0.5B with r=16 that is 13.11 MB instead of 1001.34 MB.
- **FSDP.** Checkpointed through the FSDP wrapper rather than around it.
  Measured on two V100s with `FULL_SHARD`: the checkpoint used to hold 65,792
  of the model's 131,584 elements, under the key `_flat_param`, and a save and
  restore at the same world size produced a model that was neither what was
  saved nor a fresh one.
- **The metadata beside a checkpoint describes that checkpoint.** The sidecar
  `fluidcr-ctrl` and the operator read says which step the rank reached and
  where the payload went -- `"payload": "file"` next to it, or
  `"payload": "handover"` in the Launcher's memory. It used to be written
  against the volume path even when the payload went into memory, so the
  rank-agreement check could confirm a checkpoint nobody could read.
- **Failures are loud.** A checkpoint that cannot be applied ends the run
  instead of carrying on from freshly initialised weights while reporting the
  saved step (`FLUIDCR_STRICT_RESUME=0` to opt out). Ranks compare where they
  are and stop when they disagree, rather than one of them quietly retraining
  from scratch. A handover cut short is ignored rather than passed on.
- **Cost.** The checkpoint is deserialized once per resume rather than once per
  reader (6.6 s against 8.2 s on a 5.9 GB payload); one train DataLoader is
  built per run instead of two; the GPU release no longer copies the model to
  the host moments before the process exits.

## Open problems

These are known and **not** fixed. None of them stops the examples above from
working; each is recorded so it is an accepted risk rather than a surprise.

| Problem | Effect | Verified? |
|---|---|---|
| `torch.load(..., weights_only=False)` on a shared volume | A checkpoint is an arbitrary-code-execution surface. The payload holds non-tensor objects, so the full unpickler is required for the current format. Only the shared-volume path is exposed; the in-memory handover is not. Anyone who can write there can already corrupt the run, so this is an escalation from "corrupt the training" to "run code as the training job", not a remote hole. | Measured: only `rng_states["numpy"]` blocks `weights_only=True`; storing it as plain numbers would close it without touching anything else |
| The checkpoint rendezvous has no deadline | A rank that is not at an optimizer step -- in `evaluate()`, in a generation pass -- does not reach the collective, and its peers wait. Whether this is bounded by the process group's own timeout (10 minutes for NCCL by default) or unbounded has not been tested. | No |
| Restore peaks at about twice the checkpoint in host memory | `torch.load` materialises the whole payload while the handover is still held. 168 GB for a 7B full-parameter run. `torch.load(..., mmap=True)` would bound it. | Read from the code, peak RSS not measured |
| Every DDP rank writes a full copy | The model and optimizer are identical across ranks, so an 8-rank 7B job writes 8x what it needs. A shared rank-0 payload plus small per-rank files would fix it, behind an opt-in flag -- the "identical across ranks" assumption holds for AdamW and SGD but not for every optimizer. | No |
| DeepSpeed `PipelineEngine` | FluidCR declines to adopt it and warns once at start-up, then the generic hooks take over. Optimizers built inside `deepspeed.initialize` are not tracked, so the checkpoint holds the model weights and **no optimizer state and no step**: the job comes back with trained weights but from step 0. The refusal should use the `refused` file, which `fluidcr-ctrl checkpoint --wait` reports, instead of producing an incomplete checkpoint. | Read from the code; not run, no DeepSpeed in the image used here |

Narrower, and left alone deliberately:

- `enumerate()` and `iter()` now agree on what a DataLoader is, but a
  hand-written loop over an `accelerate`-prepared loader was only ever off by
  one batch in the counted position -- the skip itself always landed.
- `test_child_cleanup` and `test_torchrun_integration` fail under load and pass
  on their own. Their assertions are wall-clock deadlines, not races; the rate
  is about one run in five on a busy machine, on unmodified `main` as well.
