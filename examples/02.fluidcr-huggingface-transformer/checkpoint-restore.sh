#!/usr/bin/env bash
# One FluidCR round for a Hugging Face Trainer example, without the operator:
# park the job (the Worker saves at the next optimizer step and exits, the
# launcher waits at its lock), CRIU-dump the container through the apiserver
# node proxy, recreate the pod from the archive, resume, and check that
# training continues from the step it saved rather than from zero.
#
#   ./checkpoint-restore.sh single-training/training-pod.yaml
#   ./checkpoint-restore.sh lora-training/training-pod.yaml
#
# Pods are restored on the node they ran on, unless DEST=<node>:<claim template>
# names another node and the ResourceClaimTemplate for its GPU (all pods):
#
#   DEST=gpu-3:fluidcr-ds-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
#
# The archive is then copied over ssh into ~/fluidcr-archives of the ssh account
# on the destination. Set SSH_<node>=<user@host> (dashes as underscores) for
# nodes not reachable by name; SSH defaults to "ssh" (e.g. SSH="sshpass -e ssh"
# with SSHPASS exported). Reading the root-owned archive on the source runs
# "$SUDO cat", SUDO defaulting to "sudo -n".
set -euo pipefail
SSH=${SSH:-ssh}
SUDO=${SUDO:-sudo -n}
cd "$(dirname "$0")"
[ $# -ge 1 ] || { echo "usage: $0 <pod.yaml> [<pod.yaml> ...]"; exit 2; }
MANIFESTS=("$@")
NS=; PODS=(); CTRS=()
for m in "${MANIFESTS[@]}"; do
  read -r ns pod ctr < <(python3 - "$m" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
print(d["metadata"]["namespace"], d["metadata"]["name"], d["spec"]["containers"][0]["name"])
PY
  )
  NS=$ns; PODS+=("$pod"); CTRS+=("$ctr")
done
ts() { date +%T; }
on_node() {
  local node=$1; shift
  if [ "$node" = "$(hostname)" ]; then bash -c "$*"; else
    local v="SSH_${node//-/_}"; $SSH "${!v:-$node}" "$*"; fi
}
status() { kubectl exec -n "$NS" "$1" -- fluidcr-ctrl status; }
# A container restored from a restored one keeps the earlier rounds' log lines:
# only what follows this round's "Snapshot complete" counts.
snapshots() { kubectl logs -n "$NS" "$1" 2>/dev/null | grep -c 'Snapshot complete' || true; }
declare -A ROUND
for pod in "${PODS[@]}"; do ROUND[$pod]=$(( $(snapshots "$pod") + 1 )); done
resumed_logs() { kubectl logs -n "$NS" "$1" 2>/dev/null | awk -v n="${ROUND[$1]}" '/Snapshot complete/{c++} c>=n'; }

echo "$(ts) parking ${PODS[*]}"
kubectl exec -n "$NS" "${PODS[0]}" -- fluidcr-ctrl checkpoint --rank all --wait
for pod in "${PODS[@]:1}"; do
  for _ in $(seq 1 300); do
    status "$pod" | python3 -c '
import json, sys
s = json.load(sys.stdin)
sys.exit(0 if s["own_lock"] and not s["gpu_holders"] else 1)' && break
    sleep 1
  done
  status "$pod" | python3 -c 'import json, sys; s = json.load(sys.stdin); sys.exit(0 if s["own_lock"] else 1)' \
    || { echo "$(ts) $pod did not park"; exit 1; }
done
# The step the Worker saved at, from the log: on the single-process handover
# the payload is in the Launcher's memory and there is no sidecar to read.
STEPS=$(kubectl logs -n "$NS" "${PODS[0]}" 2>/dev/null \
  | grep -oE 'Step [0-9]+/' | tail -1 | tr -dc '0-9')
echo "$(ts) saved around global step: ${STEPS:-unknown}"

declare -A ARCHIVE NODE RCT
for i in "${!PODS[@]}"; do
  pod=${PODS[$i]}
  NODE[$pod]=$(kubectl get pod -n "$NS" "$pod" -o jsonpath='{.spec.nodeName}')
  # Pods of one job may hold different GPU types (claim templates).
  RCT[$pod]=$(kubectl get pod -n "$NS" "$pod" -o jsonpath='{.spec.resourceClaims[0].resourceClaimTemplateName}')
  ARCHIVE[$pod]=$(kubectl create --raw "/api/v1/nodes/${NODE[$pod]}/proxy/checkpoint/$NS/$pod/${CTRS[$i]}?timeout=600" -f /dev/null \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["items"][0])')
  echo "$(ts) dumped $pod on ${NODE[$pod]}: ${ARCHIVE[$pod]}"
done
kubectl delete pod -n "$NS" "${PODS[@]}" --wait=true

for i in "${!PODS[@]}"; do
  pod=${PODS[$i]}; dst=${NODE[$pod]}; rct=${RCT[$pod]}; archive=${ARCHIVE[$pod]}
  if [ -n "${DEST:-}" ]; then dst=${DEST%%:*}; rct=${DEST#*:}; fi
  # An archive exists only on the node that wrote it.
  if [ "$dst" != "${NODE[$pod]}" ]; then
    dir=$(on_node "$dst" 'mkdir -p ~/fluidcr-archives && cd ~/fluidcr-archives && pwd')
    dest="$dir/$(basename "$archive")"
    on_node "${NODE[$pod]}" "$SUDO cat '$archive'" | on_node "$dst" "cat > '$dest'"
    archive=$dest
    echo "$(ts) archive copied ${NODE[$pod]} -> $dst:$dest"
  fi
  python3 - "${MANIFESTS[$i]}" "${CTRS[$i]}" "$archive" "$dst" "$rct" <<'PY' | kubectl create -f -
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
d["metadata"].setdefault("annotations", {})[f"checkpoint-restore.crio.io/{sys.argv[2]}"] = sys.argv[3]
d["spec"]["nodeSelector"] = {"kubernetes.io/hostname": sys.argv[4]}
d["spec"]["resourceClaims"][0]["resourceClaimTemplateName"] = sys.argv[5]
print(yaml.safe_dump(d))
PY
done
for pod in "${PODS[@]}"; do
  for _ in $(seq 1 300); do
    st=$(kubectl get pod -n "$NS" "$pod" -o jsonpath='{.status.containerStatuses[0].state}' 2>/dev/null || true)
    case "$st" in *running*) break;; *Error*|*BackOff*)
      echo "$(ts) restore of $pod failing: $st"; exit 1;; esac
    sleep 1
  done
done
echo "$(ts) restored ${PODS[*]}, resuming"
# Every pod resumes its own launcher; with a shared checkpoint directory
# `resume --all` in one pod would also release the others.
for pod in "${PODS[@]}"; do kubectl exec -n "$NS" "$pod" -- fluidcr-ctrl resume --all; done

# The Trainer must come back on the step FluidCR restored, not on step 1.
for _ in $(seq 1 120); do
  RESUMED=$(resumed_logs "${PODS[0]}" \
    | grep -oE 'Restored Trainer state.global_step = [0-9]+' | tail -1 | tr -dc '0-9')
  [ -n "$RESUMED" ] && break
  sleep 2
done
[ -n "$RESUMED" ] || { echo "the resumed run never reported a restored step"; exit 1; }
echo "$(ts) the Trainer resumed at global step $RESUMED"

# The first step it prints after the restore must follow the restored one. A
# Trainer that started over would print Step 1 here.
for _ in $(seq 1 60); do
  FIRST=$(resumed_logs "${PODS[0]}" | grep -oE '\| Step [0-9]+/' | head -1 | tr -dc '0-9')
  [ -n "$FIRST" ] && break
  sleep 2
done
echo "$(ts) first step after the restore: ${FIRST:-none}"
[ -n "$FIRST" ] && [ "$FIRST" -gt "$RESUMED" ] \
  || { echo "MISMATCH: restored at $RESUMED but the run printed step ${FIRST:-none}"; exit 1; }

resumed_logs "${PODS[0]}" | grep -E 'Restored|Resuming|\| Step ' | head -10 || true
echo "$(ts) OK"
