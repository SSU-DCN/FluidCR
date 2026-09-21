# The API image: Python for the app, kubectl for everything it says to the
# cluster.
FROM python:3.12-slim

# Pinned to the cluster's own version rather than stable.txt, for the reason the
# pod's provision-kubectl init container pins it: a client is not allowed to
# drift ahead of the API server after an upgrade.
ARG KUBECTL_VERSION=v1.35.0

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends curl ca-certificates; \
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 \
      -o /usr/local/bin/kubectl \
      "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl"; \
    chmod 0755 /usr/local/bin/kubectl; \
    apt-get purge -y curl; \
    apt-get autoremove -y; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /srv/fluidcr-api

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY templates ./templates

# Rendered manifests are kept for GET /jobs/{id}/manifest, so the directory has
# to be writable by the unprivileged user the Deployment runs as.
RUN useradd --uid 1000 --create-home fluidcr \
 && mkdir -p /tmp/fluidcr-api \
 && chown -R fluidcr:fluidcr /srv/fluidcr-api /tmp/fluidcr-api
USER 1000

EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
