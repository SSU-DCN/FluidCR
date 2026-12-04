"""Reading a manifest out of a pod, and patching one for a restore."""

import json

import pytest
import yaml
from conftest import APPLIED, ARCHIVE, POD_YAML, running_pod

from app import manifest

RESTORE_KEY = "checkpoint-restore.crio.io/trainer"


def build(**overrides) -> dict:
    arguments = {
        "pod_yaml": POD_YAML,
        "namespace": "anhvt-cr",
        "pod": "vscode-origin",
        "container": "trainer",
        "node": "gpu-1",
        "checkpoint_path": ARCHIVE,
    }
    arguments.update(overrides)
    return yaml.safe_load(manifest.build(**arguments))


# -- capture ---------------------------------------------------------------


def test_the_captured_manifest_is_the_one_that_was_applied():
    """Not the pod object: an admission webhook has rewritten that one."""
    captured = yaml.safe_load(manifest.capture(running_pod()))

    assert captured == APPLIED


def test_a_pod_without_the_annotation_captures_nothing():
    assert manifest.capture(running_pod(applied=None)) == ""
    assert manifest.capture({}) == ""


def test_an_unparseable_annotation_says_so():
    pod = running_pod()
    pod["metadata"]["annotations"][manifest.LAST_APPLIED] = "{not json"

    with pytest.raises(manifest.ManifestError, match="not valid JSON"):
        manifest.capture(pod)


# -- build -----------------------------------------------------------------


def test_the_archive_is_named_for_the_container_being_restored():
    document = build()

    assert document["metadata"]["annotations"][RESTORE_KEY] == ARCHIVE


def test_the_pod_is_pinned_to_the_node_holding_the_archive():
    """The tar is a local file: scheduling it anywhere else restores nothing."""
    document = build(node="gpu-3")

    assert document["spec"]["nodeSelector"]["kubernetes.io/hostname"] == "gpu-3"


def test_an_annotation_from_an_earlier_restore_is_dropped():
    """A leftover key would quietly restore a container nobody asked about."""
    stale = json.loads(json.dumps(APPLIED))
    stale["metadata"]["annotations"] = {
        "checkpoint-restore.crio.io/vscode": "/var/lib/kubelet/checkpoints/old.tar",
        "cluster-autoscaler.kubernetes.io/safe-to-evict": "false",
    }

    annotations = build(pod_yaml=yaml.safe_dump(stale))["metadata"]["annotations"]

    assert "checkpoint-restore.crio.io/vscode" not in annotations
    assert annotations[RESTORE_KEY] == ARCHIVE
    # Annotations that have nothing to do with a restore are left alone.
    assert annotations["cluster-autoscaler.kubernetes.io/safe-to-evict"] == "false"


def test_everything_the_archive_depends_on_is_left_alone():
    """The restored process still fits the container it was dumped from."""
    trainer = [c for c in build()["spec"]["containers"] if c["name"] == "trainer"][0]

    assert trainer["image"] == "kernel:3.2.3"
    assert trainer["resources"]["limits"]["nvidia.com/gpumem"] == 8192
    assert trainer["resources"]["limits"]["nvidia.com/gpucores"] == 30
    assert build()["spec"]["restartPolicy"] == "Never"


def test_the_name_and_namespace_come_from_the_request():
    document = build(namespace="other-ns", pod="vscode-origin-2")

    assert document["metadata"]["name"] == "vscode-origin-2"
    assert document["metadata"]["namespace"] == "other-ns"


def test_a_live_pod_dump_is_stripped_of_what_the_api_server_filled_in():
    """A body pasted from `kubectl get pod -o yaml` is rejected on apply otherwise."""
    dumped = json.loads(json.dumps(APPLIED))
    dumped["metadata"].update({"uid": "7c1161f3", "resourceVersion": "12345"})
    dumped["spec"]["nodeName"] = "gpu-1"
    dumped["status"] = {"phase": "Running"}

    document = build(pod_yaml=yaml.safe_dump(dumped))

    assert "uid" not in document["metadata"]
    assert "resourceVersion" not in document["metadata"]
    assert "nodeName" not in document["spec"]
    assert "status" not in document


@pytest.mark.parametrize(
    ("pod_yaml", "expected"),
    [
        ("", "the manifest is empty"),
        ("   \n", "the manifest is empty"),
        ("- a\n- b\n", "not a YAML mapping"),
        ("kind: Deployment\n", "is a Deployment, not a Pod"),
        ("kind: Pod\nspec: {containers: [{name: vscode}]}\n", "no container named 'trainer'"),
        ("kind: Pod\nspec: {}\n", "no container named 'trainer'"),
        ("kind: Pod\nspec: [oops\n", "not valid YAML"),
    ],
)
def test_a_manifest_that_cannot_be_restored_from_says_why(pod_yaml, expected):
    with pytest.raises(manifest.ManifestError, match=expected):
        build(pod_yaml=pod_yaml)
