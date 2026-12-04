#!/usr/bin/env bash
# One checkpoint and resume round on this machine, no cluster needed.
#
#   ./migrate.sh                       # Qwen2.5-0.5B, bf16, request at step 30
#   LORA=1 ./migrate.sh                # LoRA adapter: a far smaller checkpoint
#   PRECISION=fp16 AT=40 ./migrate.sh
#   MODEL_ID= ./migrate.sh             # no hub access: a small local model
#
# It starts the training under fluidcr-launcher in the GPU image, asks for a
# checkpoint with fluidcr-ctrl -- the same command the operator runs -- and then
# removes the launcher's lock, which is what happens after a CRIU dump and
# restore. Training continues from the step, epoch and batch it saved.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE=${IMAGE:-192.168.40.246:30080/anhvt/kernel-huggingface-gpu:3.2.3-cu128}
REPO=$(cd ../../.. && pwd)
WORK=${WORK:-/tmp/fluidcr-hf-local}
AT=${AT:-30}
NAME=${NAME:-fluidcr-hf-local}

mkdir -p "$WORK/ckpt" "$WORK/hf-cache"
rm -rf "${WORK:?}/ckpt/"* "$WORK/train.log"
docker rm -f "$NAME" >/dev/null 2>&1 || true
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

docker run -d --name "$NAME" --gpus all --ipc=host \
  -e HF_HOME=/hf \
  -e MODEL_ID="${MODEL_ID-Qwen/Qwen2.5-0.5B}" \
  -e MAX_STEPS="${MAX_STEPS:-60}" \
  -e PRECISION="${PRECISION:-bf16}" \
  -e LORA="${LORA:-0}" \
  -e STEP_DELAY="${STEP_DELAY:-0.2}" \
  -e FLUIDCR_CHECKPOINT_DIR=/work/ckpt \
  -e FLUIDCR_CHECKPOINT_PATH=/work/ckpt/latest.pt \
  -v "$WORK/hf-cache:/hf" -v "$WORK:/work" \
  -v "$REPO:/fluidcr-src:ro" -v "$PWD:/example:ro" \
  "$IMAGE" bash -lc '
    set -e
    cp -r /fluidcr-src /tmp/fluidcr && pip install -q -e /tmp/fluidcr
    if [ "${LORA:-0}" = "1" ]; then pip install -q peft; fi
    exec fluidcr-launcher --debug python -u /example/train.py
  ' >/dev/null

echo ">>> training; waiting for step $AT"
for _ in $(seq 1 600); do
  docker logs "$NAME" 2>&1 | grep -q "| Step $AT/" && break
  sleep 1
done
docker logs "$NAME" 2>&1 | grep -E "^model |\| Step " | tail -3

echo ">>> asking for a checkpoint (what the operator does)"
docker exec "$NAME" fluidcr-ctrl checkpoint --rank all --wait
docker exec "$NAME" fluidcr-ctrl status || true

echo ">>> releasing the lock, as a controller does after the CRIU round"
rm -f "$WORK/ckpt/lock"

for _ in $(seq 1 300); do
  docker logs "$NAME" 2>&1 | grep -q "^done |" && break
  sleep 1
done
echo ">>> what the resumed run reports"
docker logs "$NAME" 2>&1 | grep -E "Restored|Resuming|^done \|" | tail -12
