#!/usr/bin/env python3
"""Moves kubelet CRIU checkpoint archives onto shared storage.

The kubelet writes every archive into /var/lib/kubelet/checkpoints on the node
that ran the pod, and a restore can only read an archive at a path that exists
on the node the restored pod lands on. Moving the archive onto storage every
node mounts at the same path (an NFS export, typically) is what lets a restore
land anywhere.

Only a process on the node can do that: the archives are root-only files under
/var/lib/kubelet, and the kubelet API has no verb to read them back. So this
runs as a DaemonSet, one small HTTP server per node, and whoever took the
checkpoint asks the server on that node to move it:

    POST /stage   {"source": "/var/lib/kubelet/checkpoints/checkpoint-...tar",
                   "dest": "fluidcr/<namespace>/<name>.tar",
                   "remove_source": true}
      -> {"dest": "fluidcr/<namespace>/<name>.tar", "bytes": 512000000}

    POST /delete  {"dest": "fluidcr/<namespace>/<name>.tar"}
      -> {"deleted": true}

    GET  /healthz -> {"status": "ok"}

`dest` is relative to the storage root and is what a restore annotation is
built from. Every call except /healthz needs `Authorization: Bearer <token>`.
"""

import hmac
import json
import os
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple

DEFAULT_SOURCE_DIR = "/var/lib/kubelet/checkpoints"
DEFAULT_STORAGE_DIR = "/shared-pvc/checkpoint-storage"
DEFAULT_PORT = 8299

# Bodies are a few paths; anything larger is not a request this server makes sense of.
MAX_BODY = 16 * 1024


class Refused(ValueError):
    """A request that names something this server will not touch."""


def resolve_source(source_dir: str, path: str) -> str:
    """The archive to move: a .tar directly inside the kubelet directory."""
    if not path or not os.path.isabs(path):
        raise Refused("source must be an absolute path")
    real = os.path.realpath(path)
    if os.path.dirname(real) != os.path.realpath(source_dir):
        raise Refused(f"source must be directly inside {source_dir}")
    if not real.endswith(".tar"):
        raise Refused("source must be a .tar archive")
    if not os.path.isfile(real):
        raise Refused(f"no archive at {path}")
    return real


def resolve_dest(storage_dir: str, dest: str) -> str:
    """Where under the storage root an archive goes; never outside of it."""
    if not dest or os.path.isabs(dest) or "\\" in dest:
        raise Refused("dest must be a relative path")
    parts = dest.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise Refused("dest must not contain empty, '.' or '..' segments")
    if not dest.endswith(".tar"):
        raise Refused("dest must end in .tar")
    root = os.path.realpath(storage_dir)
    target = os.path.realpath(os.path.join(root, *parts))
    if os.path.commonpath([root, target]) != root:
        raise Refused("dest escapes the storage root")
    return target


def stage(source: str, target: str, remove_source: bool) -> int:
    """Copy the archive into place atomically, then drop the node-local copy.

    The copy goes to a sibling temp file first and is renamed only once it is
    complete and flushed, so a restore can never read half an archive.
    """
    os.makedirs(os.path.dirname(target), mode=0o750, exist_ok=True)
    partial = f"{target}.partial-{os.getpid()}"
    try:
        with open(source, "rb") as src, open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.chmod(partial, 0o600)
        os.replace(partial, target)
    except BaseException:
        try:
            os.unlink(partial)
        except OSError:
            pass
        raise
    size = os.path.getsize(target)
    if remove_source:
        os.unlink(source)
    return size


def delete(target: str) -> bool:
    try:
        os.unlink(target)
    except FileNotFoundError:
        return False
    return True


class Handler(BaseHTTPRequestHandler):
    source_dir = DEFAULT_SOURCE_DIR
    storage_dir = DEFAULT_STORAGE_DIR
    token = ""

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._reply(200, {"status": "ok"})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._reply(401, {"error": "missing or wrong bearer token"})
            return
        try:
            body = self._body()
            if self.path == "/stage":
                source = resolve_source(self.source_dir, str(body.get("source", "")))
                target = resolve_dest(self.storage_dir, str(body.get("dest", "")))
                size = stage(source, target, bool(body.get("remove_source", True)))
                print(f"archive-stager: staged {source} -> {target} ({size} bytes)", flush=True)
                self._reply(200, {"dest": body["dest"], "bytes": size})
            elif self.path == "/delete":
                target = resolve_dest(self.storage_dir, str(body.get("dest", "")))
                deleted = delete(target)
                print(f"archive-stager: delete {target}: {deleted}", flush=True)
                self._reply(200, {"deleted": deleted})
            else:
                self._reply(404, {"error": "not found"})
        except Refused as refused:
            self._reply(400, {"error": str(refused)})
        except OSError as failed:
            print(f"archive-stager: {self.path} failed: {failed}", file=sys.stderr, flush=True)
            self._reply(500, {"error": f"{type(failed).__name__}: {failed}"})

    def _authorized(self) -> bool:
        scheme, _, given = (self.headers.get("Authorization") or "").partition(" ")
        return bool(self.token) and scheme.lower() == "bearer" and hmac.compare_digest(given.strip(), self.token)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise Refused("request body too large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError as bad:
            raise Refused(f"body is not JSON: {bad}") from bad
        if not isinstance(body, dict):
            raise Refused("body must be a JSON object")
        return body

    def _reply(self, code: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        pass


def build_server(port: int, source_dir: str, storage_dir: str, token: str) -> Tuple[ThreadingHTTPServer, type]:
    handler = type(
        "BoundHandler", (Handler,), {"source_dir": source_dir, "storage_dir": storage_dir, "token": token}
    )
    return ThreadingHTTPServer(("0.0.0.0", port), handler), handler


def main(argv: Optional[list] = None) -> int:
    token = os.environ.get("STAGER_TOKEN", "")
    if not token:
        print("archive-stager: STAGER_TOKEN is required", file=sys.stderr)
        return 2
    port = int(os.environ.get("STAGER_PORT", DEFAULT_PORT))
    source_dir = os.environ.get("STAGER_SOURCE_DIR", DEFAULT_SOURCE_DIR)
    storage_dir = os.environ.get("STAGER_STORAGE_DIR", DEFAULT_STORAGE_DIR)
    server, _ = build_server(port, source_dir, storage_dir, token)
    print(f"archive-stager: serving :{port}, {source_dir} -> {storage_dir}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
