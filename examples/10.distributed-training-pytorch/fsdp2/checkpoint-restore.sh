#!/usr/bin/env bash
# One FluidCR round for the FSDP2 example, without the operator.
#
#   ./checkpoint-restore.sh                # TARGETS=2,3: partial migration
#   TARGETS=all ./checkpoint-restore.sh    # every rank is checkpointed
#
# Partial migration: the target ranks save their FSDP2 shard at the same
# optimizer step and exit, their launchers park, and each target container is
# CRIU-dumped, deleted and recreated from its archive. The other ranks are
# survivors: they tear down NCCL and stay paused with their shards in VRAM
# until the targets are back, then rebuild the process group and go on. One
# `fluidcr-ctrl resume --all` releases both sides.
#
# Checks: every target resumes from the step it saved, every survivor rejoins
# (same pod UID, FSDP2 meshes rebound), and the first step all ranks log after
# the round is the same.
#
# Targets are restored on the node they ran on, unless DEST=<node>:<claim
# template> names another node and the ResourceClaimTemplate for its GPU. The
# archive is then copied over ssh (SSH, SSH_<node>, SUDO as in
# ../../01.fluidcr-deepspeed/checkpoint-restore.sh).
set -euo pipefail
SSH=${SSH:-ssh}
SUDO=${SUDO:-sudo -n}
TARGETS=${TARGETS:-2,3}
MANIFEST=${MANIFEST:-training-pods.yaml}
cd "$(dirname "$0")"

NS=fluidcr-demo
CTR=trainer
WORLD=$(python3 - "$MANIFEST" <<'PY'
import sys, yaml
print(sum(1 for d in yaml.safe_load_all(open(sys.argv[1])) if d and d["kind"] == "Pod"))
PY
)
pod_of() { echo "fluidcr-fsdp2-$1"; }
if [ "$TARGETS" = "all" ]; then
  TGT=($(seq 0 $((WORLD - 1)))); SURV=()
else
  IFS=, read -r -a TGT <<< "$TARGETS"; SURV=()
  for r in $(seq 0 $((WORLD - 1))); do
    [[ " ${TGT[*]} " == *" $r "* ]] || SURV+=("$r")
  done
fi
# The request goes to one pod: a survivor if there is one, since it stays up.
COORD=$(pod_of "${SURV[0]:-0}")

ts() { date +%T; }
on_node() {
  local node=$1; shift
  if [ "$node" = "$(hostname)" ]; then bash -c "$*"; else
    local v="SSH_${node//-/_}"; $SSH "${!v:-$node}" "$*"; fi
}
status() { kubectl exec -n "$NS" "$1" -- fluidcr-ctrl status; }
field() { python3 -c "import json,sys; print(json.load(sys.stdin)$1)"; }
count() { kubectl logs -n "$NS" "$1" 2>/dev/null | grep -c "$2" || true; }
# Log lines after the N-th occurrence of a marker (earlier rounds stay in the log).
after() { kubectl logs -n "$NS" "$1" 2>/dev/null | awk -v m="$2" -v n="$3" 'index($0, m){c++} c>=n'; }

declare -A MARK SINCE UID_BEFORE
for r in "${TGT[@]}"; do p=$(pod_of "$r"); MARK[$p]="Snapshot complete"; SINCE[$p]=$(( $(count "$p" "Snapshot complete") + 1 )); done
for r in "${SURV[@]}"; do p=$(pod_of "$r"); MARK[$p]="Survivor rejoined"; SINCE[$p]=$(( $(count "$p" "Survivor rejoined") + 1 ))
  UID_BEFORE[$p]=$(kubectl get pod -n "$NS" "$p" -o jsonpath='{.metadata.uid}'); done

echo "$(ts) world=$WORLD targets=${TGT[*]} survivors=${SURV[*]:-none}, request via $COORD"
if [ ${#SURV[@]} -eq 0 ]; then
  kubectl exec -n "$NS" "$COORD" -- fluidcr-ctrl checkpoint --rank all --wait >/dev/null
else
  kubectl exec -n "$NS" "$COORD" -- fluidcr-ctrl checkpoint --rank "$TARGETS" >/dev/null
fi

# Targets: parked at their lock with nothing left on the GPU.
# Survivors: sitting at their pause-lock.
for r in "${TGT[@]}" "${SURV[@]}"; do
  p=$(pod_of "$r")
  if [[ " ${TGT[*]} " == *" $r "* ]]; then
    check='0 if s["own_lock"] and not s["gpu_holders"] else 1'
  else
    check='0 if s["own_pause_lock"] else 1'
  fi
  ok=1
  for _ in $(seq 1 300); do
    if status "$p" | python3 -c "import json,sys; s=json.load(sys.stdin); sys.exit($check)"; then ok=0; break; fi
    sleep 1
  done
  [ $ok -eq 0 ] || { echo "$(ts) $p did not reach its parked state"; exit 1; }
done
declare -A STEP
for r in "${TGT[@]}"; do p=$(pod_of "$r"); STEP[$p]=$(status "$p" | field '["own_global_step"]'); done
echo "$(ts) targets saved at steps: $(for r in "${TGT[@]}"; do printf '%s ' "${STEP[$(pod_of "$r")]}"; done)"
[ ${#SURV[@]} -eq 0 ] || echo "$(ts) survivors paused: $(status "$COORD" | field '["pause_locks"]')"

declare -A ARCHIVE NODE RCT
for r in "${TGT[@]}"; do
  p=$(pod_of "$r")
  NODE[$p]=$(kubectl get pod -n "$NS" "$p" -o jsonpath='{.spec.nodeName}')
  RCT[$p]=$(kubectl get pod -n "$NS" "$p" -o jsonpath='{.spec.resourceClaims[0].resourceClaimTemplateName}')
  ARCHIVE[$p]=$(kubectl create --raw "/api/v1/nodes/${NODE[$p]}/proxy/checkpoint/$NS/$p/$CTR?timeout=600" -f /dev/null \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["items"][0])')
  echo "$(ts) dumped $p on ${NODE[$p]}: ${ARCHIVE[$p]}"
done
kubectl delete pod -n "$NS" $(for r in "${TGT[@]}"; do pod_of "$r"; done) --wait=true

for r in "${TGT[@]}"; do
  p=$(pod_of "$r"); dst=${NODE[$p]}; rct=${RCT[$p]}; archive=${ARCHIVE[$p]}
  if [ -n "${DEST:-}" ]; then dst=${DEST%%:*}; rct=${DEST#*:}; fi
  if [ "$dst" != "${NODE[$p]}" ]; then
    dir=$(on_node "$dst" 'mkdir -p ~/fluidcr-archives && cd ~/fluidcr-archives && pwd')
    dest="$dir/$(basename "$archive")"
    on_node "${NODE[$p]}" "$SUDO cat '$archive'" | on_node "$dst" "cat > '$dest'"
    archive=$dest
    echo "$(ts) archive copied ${NODE[$p]} -> $dst:$dest"
  fi
  python3 - "$MANIFEST" "$p" "$CTR" "$archive" "$dst" "$rct" <<'PY' | kubectl create -f -
import sys, yaml
manifest, pod, ctr, archive, node, rct = sys.argv[1:]
d = next(d for d in yaml.safe_load_all(open(manifest)) if d and d["metadata"]["name"] == pod)
d["metadata"].setdefault("annotations", {})[f"checkpoint-restore.crio.io/{ctr}"] = archive
d["spec"]["nodeSelector"] = {"kubernetes.io/hostname": node}
d["spec"]["resourceClaims"][0]["resourceClaimTemplateName"] = rct
print(yaml.safe_dump(d))
PY
done
for r in "${TGT[@]}"; do
  p=$(pod_of "$r")
  for _ in $(seq 1 300); do
    st=$(kubectl get pod -n "$NS" "$p" -o jsonpath='{.status.containerStatuses[0].state}' 2>/dev/null || true)
    case "$st" in *running*) break;; *Error*|*BackOff*)
      echo "$(ts) restore of $p failing: $st"; exit 1;; esac
    sleep 1
  done
done
echo "$(ts) restored targets, resuming"
# The checkpoint directory is shared: one call clears every lock and pause-lock.
kubectl exec -n "$NS" "$COORD" -- fluidcr-ctrl resume --all >/dev/null

fail=0
for r in "${TGT[@]}"; do
  p=$(pod_of "$r"); got=
  for _ in $(seq 1 120); do
    got=$(after "$p" "${MARK[$p]}" "${SINCE[$p]}" | grep -oE 'resuming from global step [0-9]+' | awk '{print $NF}' | head -1 || true)
    [ -n "$got" ] && break; sleep 2
  done
  echo "$(ts) $p (target) saved ${STEP[$p]}, resumed ${got:-none}"
  [ "$got" = "${STEP[$p]}" ] || fail=1
done
for r in "${SURV[@]}"; do
  p=$(pod_of "$r"); ok=
  for _ in $(seq 1 120); do
    [ "$(count "$p" "Survivor rejoined")" -ge "${SINCE[$p]}" ] && { ok=1; break; }; sleep 2
  done
  uid=$(kubectl get pod -n "$NS" "$p" -o jsonpath='{.metadata.uid}')
  rebound=$(after "$p" "Unparked" "${SINCE[$p]}" | grep -o 'Rebound [0-9]* FSDP2 mesh' | head -1 || true)
  echo "$(ts) $p (survivor) rejoined=${ok:-no} same_pod=$([ "$uid" = "${UID_BEFORE[$p]}" ] && echo yes || echo no) ${rebound:-no FSDP2 rebind logged}"
  [ -n "$ok" ] && [ "$uid" = "${UID_BEFORE[$p]}" ] && [ -n "$rebound" ] || fail=1
done

# The first progress line every rank prints after the round must be the same
# step on every rank: a rank that resumed elsewhere would log another one.
sleep 30
declare -A FIRST
for r in $(seq 0 $((WORLD - 1))); do
  p=$(pod_of "$r")
  FIRST[$r]=$(after "$p" "${MARK[$p]}" "${SINCE[$p]}" | grep -oE 'Epoch [0-9]+ \| Step [0-9]+/[0-9]+ \| global [0-9]+' | head -1 || true)
  echo "$(ts) rank $r first step after the round: ${FIRST[$r]:-none}"
done
for r in $(seq 1 $((WORLD - 1))); do [ "${FIRST[$r]}" = "${FIRST[0]}" ] && [ -n "${FIRST[0]}" ] || fail=1; done
[ $fail -eq 0 ] || { echo "$(ts) FAILED"; exit 1; }
echo "$(ts) OK"
