"""The pod manifest: how it is kept, and how a restore patches it.

Nothing here touches the cluster. Two pure steps, so both can be read and
tested on their own:

* `capture` pulls the manifest back out of a running pod. Not the pod as the
  API server holds it -- an admission webhook has rewritten that. The
  hami-dra webhook, for one, replaces the trainer's `nvidia.com/gpumem` and
  `nvidia.com/gpucores` with a reference to a generated ResourceClaim that
  belongs to the pod being replaced. Applying that back would bind the new pod
  to the old pod's claim. `kubectl.kubernetes.io/last-applied-configuration`
  is the manifest as it was written, before any webhook saw it, so that is
  what a restore starts from and what the webhook gets to rewrite again.
* `build` patches the handful of fields a restore changes and leaves
  everything else -- image, resources, env, volumes, init containers -- as it
  was, because the restored process still fits the container the archive was
  taken from.
"""

import json
from typing import Any, Dict, List

import yaml

LAST_APPLIED = "kubectl.kubernetes.io/last-applied-configuration"
RESTORE_ANNOTATION_PREFIX = "checkpoint-restore.crio.io/"
HOSTNAME_LABEL = "kubernetes.io/hostname"

# Fields the API server fills in. A manifest that came from `capture` has none
# of them, but a hand-written body might be a `kubectl get pod -o yaml` dump,
# and those are rejected on apply rather than ignored.
RUNTIME_METADATA = (
    "uid",
    "resourceVersion",
    "creationTimestamp",
    "generation",
    "ownerReferences",
    "managedFields",
    "selfLink",
    "deletionTimestamp",
)


class ManifestError(ValueError):
    """A manifest that cannot be restored from, with the reason in its message."""


def capture(pod_object: Dict[str, Any]) -> str:
    """The pod as it was applied, as YAML. Empty if the pod does not carry it."""
    annotations = (pod_object.get("metadata") or {}).get("annotations") or {}
    applied = annotations.get(LAST_APPLIED)
    if not applied:
        return ""

    try:
        document = json.loads(applied)
    except json.JSONDecodeError as err:
        raise ManifestError(f"{LAST_APPLIED} is not valid JSON: {err}") from err

    return dump(document)


def build(
    pod_yaml: str,
    namespace: str,
    pod: str,
    container: str,
    node: str,
    checkpoint_path: str,
) -> str:
    """The manifest to apply: the captured one with four fields patched."""
    document = _parse(pod_yaml)

    metadata = document.setdefault("metadata", {})
    metadata["name"] = pod
    metadata["namespace"] = namespace
    for field in RUNTIME_METADATA:
        metadata.pop(field, None)

    annotations = dict(metadata.get("annotations") or {})
    # Every key of the prefix goes first: one left over from an earlier restore
    # would quietly bring back a container this request said nothing about.
    for key in [key for key in annotations if key.startswith(RESTORE_ANNOTATION_PREFIX)]:
        del annotations[key]
    annotations.pop(LAST_APPLIED, None)
    annotations[RESTORE_ANNOTATION_PREFIX + container] = checkpoint_path
    metadata["annotations"] = annotations

    spec = document.setdefault("spec", {})
    _require_container(spec, container)
    # The archive is a file on the node that wrote it, so the pod is pinned
    # rather than scheduled.
    node_selector = dict(spec.get("nodeSelector") or {})
    node_selector[HOSTNAME_LABEL] = node
    spec["nodeSelector"] = node_selector
    spec.pop("nodeName", None)
    document.pop("status", None)

    return dump(document)


def dump(document: Dict[str, Any]) -> str:
    """YAML in the order the fields were written, not alphabetical.

    Block style, wide, and unicode as itself. The default would fold a
    container's startup script into a double-quoted scalar, which escapes every
    newline, every quote in the shell code, every em dash, and then breaks the
    long result across lines with backslash continuations. That YAML is a
    string inside the JSON answer, so each of those backslashes is doubled
    again, and a caller who copies the answer by hand rather than piping it
    loses a level and gets `Invalid \\escape`. A literal block keeps the script
    looking like the file it came from.
    """
    return yaml.dump(
        document,
        Dumper=_BlockDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=4096,
    )


def _represent_str(dumper: yaml.Dumper, data: str) -> yaml.ScalarNode:
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


class _BlockDumper(yaml.SafeDumper):
    """safe_dump, except that a multi-line string stays multi-line."""


_BlockDumper.add_representer(str, _represent_str)


def _parse(pod_yaml: str) -> Dict[str, Any]:
    if not pod_yaml.strip():
        raise ManifestError("the manifest is empty")
    try:
        document = yaml.safe_load(pod_yaml)
    except yaml.YAMLError as err:
        raise ManifestError(f"the manifest is not valid YAML: {err}") from err

    if not isinstance(document, dict):
        raise ManifestError("the manifest is not a YAML mapping")
    if document.get("kind") != "Pod":
        raise ManifestError(f"the manifest is a {document.get('kind') or 'document'}, not a Pod")
    return document


def _require_container(spec: Dict[str, Any], container: str) -> None:
    containers: List[Dict[str, Any]] = spec.get("containers") or []
    names = [str(item.get("name")) for item in containers if isinstance(item, dict)]
    if container not in names:
        raise ManifestError(
            f"the manifest has no container named {container!r} "
            f"(it has: {', '.join(names) or 'none'})"
        )
