#!/bin/sh
# Creates what ../lab.yaml and ../notebook.yaml mount:
#   Secret notebook-eg-key: RSA key pair. private.pem decrypts the kernel
#     launcher's connection info; public.b64 is fed to the kernel pod as
#     PUBLIC_KEY. Generated once, kept if it already exists.
#   ConfigMap notebook-eg-lab: the files in this directory.
set -eu
NS=anhvt-cr
DIR=$(cd "$(dirname "$0")" && pwd)

if ! kubectl get secret notebook-eg-key -n "$NS" >/dev/null 2>&1; then
  T=$(mktemp -d)
  trap 'rm -rf "$T"' EXIT
  openssl genrsa -out "$T/private.pem" 2048 2>/dev/null
  openssl rsa -in "$T/private.pem" -pubout -outform DER 2>/dev/null | base64 -w0 > "$T/public.b64"
  kubectl create secret generic notebook-eg-key -n "$NS" \
    --from-file=private.pem="$T/private.pem" --from-file=public.b64="$T/public.b64"
fi

kubectl create configmap notebook-eg-lab -n "$NS" \
  --from-file="$DIR/attach_kernel.py" --from-file="$DIR/kernel.json" \
  --from-file="$DIR/jupyter_server_config.py" --from-file="$DIR/start.sh" \
  --dry-run=client -o yaml | kubectl apply -f -
