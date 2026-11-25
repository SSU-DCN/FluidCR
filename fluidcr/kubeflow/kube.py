"""``kubectl`` calls used by fluidcr.kubeflow."""

import json
import subprocess
from typing import Any, Dict, List, Optional

KUBECTL = "kubectl"


class KubeError(RuntimeError):
    """A ``kubectl`` call failed."""


def run(args: List[str], *, input_text: Optional[str] = None, timeout: float = 120) -> str:
    """Run ``kubectl <args>`` and return its stdout."""
    try:
        proc = subprocess.run(
            [KUBECTL, *args],
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise KubeError(f"kubectl {' '.join(args)}: timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        raise KubeError(f"kubectl {' '.join(args)}: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def get(kind: str, name: str, namespace: str) -> Optional[Dict[str, Any]]:
    """The object as a dict, or None when it does not exist."""
    try:
        return json.loads(run(["get", kind, name, "-n", namespace, "-o", "json"]))
    except KubeError as exc:
        if "NotFound" in str(exc) or "not found" in str(exc):
            return None
        raise


def list_objects(kind: str, namespace: str, selector: str) -> List[Dict[str, Any]]:
    return json.loads(run(["get", kind, "-n", namespace, "-l", selector, "-o", "json"]))["items"]


def patch(kind: str, name: str, namespace: str, patch_type: str, body: Any) -> None:
    run(["patch", kind, name, "-n", namespace, f"--type={patch_type}", "-p", json.dumps(body)])


def exec_in(pod: str, namespace: str, command: List[str], *, container: Optional[str] = None,
            timeout: float = 600) -> str:
    args = ["exec", "-n", namespace, pod]
    if container:
        args += ["-c", container]
    return run([*args, "--", *command], timeout=timeout)


def logs(pod: str, namespace: str, container: Optional[str] = None) -> str:
    args = ["logs", "-n", namespace, pod]
    if container:
        args += ["-c", container]
    try:
        return run(args, timeout=60)
    except KubeError:
        return ""


def checkpoint_container(node: str, namespace: str, pod: str, container: str,
                         timeout: int = 600) -> str:
    """CRIU-dump one container through the kubelet checkpoint API; the archive path on *node*."""
    out = run(
        ["create", "--raw",
         f"/api/v1/nodes/{node}/proxy/checkpoint/{namespace}/{pod}/{container}?timeout={timeout}",
         "-f", "/dev/null"],
        timeout=timeout + 30,
    )
    items = json.loads(out).get("items") or []
    if not items:
        raise KubeError(f"kubelet on {node} returned no archive for {pod}/{container}")
    return items[0]
