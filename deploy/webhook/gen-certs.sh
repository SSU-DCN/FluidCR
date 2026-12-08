#!/usr/bin/env bash
# Generate a self-signed CA + serving cert for the FluidCR webhook, store them
# in the fluidcr-webhook-tls Secret, and patch the caBundle into the
# MutatingWebhookConfiguration. Use this only when cert-manager is unavailable.
set -euo pipefail

NS="fluidcr-system"
SVC="fluidcr-webhook"
SECRET="fluidcr-webhook-tls"
WEBHOOK_CFG="fluidcr-inject"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

CN="${SVC}.${NS}.svc"

cat >"$TMP/csr.conf" <<EOF
[req]
req_extensions = v3_req
distinguished_name = dn
[dn]
[v3_req]
keyUsage = keyEncipherment, dataEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt
[alt]
DNS.1 = ${SVC}.${NS}.svc
DNS.2 = ${SVC}.${NS}.svc.cluster.local
EOF

openssl genrsa -out "$TMP/ca.key" 2048
openssl req -x509 -new -nodes -key "$TMP/ca.key" -subj "/CN=fluidcr-webhook-ca" -days 3650 -out "$TMP/ca.crt"

openssl genrsa -out "$TMP/tls.key" 2048
openssl req -new -key "$TMP/tls.key" -subj "/CN=${CN}" -out "$TMP/tls.csr" -config "$TMP/csr.conf"
openssl x509 -req -in "$TMP/tls.csr" -CA "$TMP/ca.crt" -CAkey "$TMP/ca.key" -CAcreateserial \
  -out "$TMP/tls.crt" -days 3650 -extensions v3_req -extfile "$TMP/csr.conf"

kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" create secret tls "$SECRET" \
  --cert="$TMP/tls.crt" --key="$TMP/tls.key" \
  --dry-run=client -o yaml | kubectl apply -f -

CA_BUNDLE="$(base64 -w0 < "$TMP/ca.crt")"
kubectl patch mutatingwebhookconfiguration "$WEBHOOK_CFG" --type=json \
  -p "[{\"op\":\"replace\",\"path\":\"/webhooks/0/clientConfig/caBundle\",\"value\":\"${CA_BUNDLE}\"}]"

echo "Certs generated and caBundle patched into ${WEBHOOK_CFG}."
