#!/usr/bin/env bash
# One FluidCR round for a DeepSpeed example, without the operator: park the job
# (every rank saves the engine at the same step and exits, the launcher
# processes above them follow), CRIU-dump each container through the apiserver
# node proxy, recreate the pods from the archives, resume, and check that every
# rank continues from the saved step and epoch.
#
#   ./checkpoint-restore.sh single-training/training-pod.yaml
#   ./checkpoint-restore.sh distributed-training/training-pod.yaml
#   ./checkpoint-restore.sh multi-pod-training/rank0-pod.yaml multi-pod-training/rank1-pod.yaml
#
# With several pods the request goes to the first one only: the ranks agree on
# it at the next engine step, and the script waits for every pod to park.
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
# One engine global step per DeepSpeed rank.
STEPS=$(status "${PODS[0]}" | python3 -c '
import json, sys
s = json.load(sys.stdin)
steps = list(s["deepspeed_rank_steps"].values()) or [s["own_global_step"]]
print(" ".join(str(v) for v in steps))')
echo "$(ts) ranks saved at global steps: $STEPS"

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

# Every rank must report resuming from the step it saved.
all_resumed_logs() { for pod in "${PODS[@]}"; do resumed_logs "$pod"; done; }
for _ in $(seq 1 120); do
  RESUMED=$(all_resumed_logs \
    | grep -oE 'resuming from global step [0-9]+' \
    | awk '{print $NF}' | sort -n | xargs || true)
  [ "$(echo "$RESUMED" | wc -w)" -eq "$(echo "$STEPS" | wc -w)" ] && break
  sleep 2
done
SAVED_SORTED=$(echo "$STEPS" | tr ' ' '\n' | sort -n | xargs)
echo "$(ts) ranks resumed from global steps: ${RESUMED:-none}"
[ "$RESUMED" = "$SAVED_SORTED" ] || { echo "MISMATCH: saved $SAVED_SORTED, resumed ${RESUMED:-none}"; exit 1; }
sleep 20
# The first epoch the script prints must be the saved one (or the next, when
# the save fell on an epoch's last batch): a restarted epoch counter would
# still pass the step check above.
for pod in "${PODS[@]}"; do
  EPOCH=$(resumed_logs "$pod" | grep -o 'Resuming from epoch [0-9]*' | head -1 | awk '{print $4}' || true)
  SHOWN=$(resumed_logs "$pod" | sed 's/\x1b\[[0-9;]*m//g' | grep -o 'Epoch [0-9]* | Step' | head -1 | awk '{print $2}' || true)
  if [ -n "$EPOCH" ] && [ "$SHOWN" != "$EPOCH" ] && [ "$SHOWN" != "$((EPOCH + 1))" ]; then
    echo "EPOCH MISMATCH in $pod: resumed epoch $EPOCH, script shows epoch $SHOWN"; exit 1
  fi
  resumed_logs "$pod" | grep -E 'Resuming|resuming|Epoch' | head -4 || true
done
echo "$(ts) OK"
