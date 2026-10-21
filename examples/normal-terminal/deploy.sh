#!/usr/bin/env bash
# Sinh key test, dien vao pod.yaml roi apply. Khong ghi de pod.yaml goc.
set -euo pipefail

NS=${NS:-anhvt-cr}
POD=cnlab-sshd-test
PORT=${PORT:-12222}
HERE=$(cd "$(dirname "$0")" && pwd)

# Key mac dinh nam canh script, khong phai canh thu muc dang dung. Duong dan
# tuong doi o day se hong ngay khi ban chay lenh ssh tu thu muc khac.
KEY=${KEY:-$HERE/cnlab-k8s-key}
case "$KEY" in /*) ;; *) KEY=$(cd "$(dirname "$KEY")" && pwd)/$(basename "$KEY") ;; esac

[ -f "$KEY" ] || { ssh-keygen -t ed25519 -N '' -C 'cnlab-k8s-test' -f "$KEY" >/dev/null; echo "da tao key: $KEY"; }

RENDERED=$(mktemp)
trap 'rm -f "$RENDERED"' EXIT
sed "s|__AUTHORIZED_KEYS_B64__|$(base64 -w0 < "$KEY.pub")|" "$HERE/pod.yaml" > "$RENDERED"

kubectl apply -f "$RENDERED"
kubectl wait --for=condition=Ready "pod/$POD" -n "$NS" --timeout=180s

cat <<MSG

Pod da san sang. Mo port-forward o terminal khac:

  kubectl port-forward -n $NS pod/$POD $PORT:2222

roi SSH vao:

  ssh -i $KEY -o StrictHostKeyChecking=no -o IdentitiesOnly=yes \\
      -p $PORT cnlabuser@127.0.0.1

Xem trang thai daemon tu ngoai (khong can SSH):

  kubectl exec -n $NS $POD -c kernel -- /remote-dev/cnlab-sshd status

Xoa:

  kubectl delete pod/$POD secret/cnlab-sshd-test-keys -n $NS
MSG
