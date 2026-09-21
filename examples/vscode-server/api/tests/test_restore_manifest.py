"""Building the pod that gets applied."""

import pytest
import yaml
from conftest import ARCHIVE

from app.jobs import JobFailure
from app.models import RestoreRequest
from app.restore import RESTORE_ANNOTATION_PREFIX, TEMPLATE_PATH, build_manifest, load_template


def request(**overrides) -> RestoreRequest:
    payload = {
        "namespace": "anhvt",
        "pod": "vscode-split-restored",
        "container": "trainer",
        "checkpoint_path": ARCHIVE,
        "node": "gpu-1",
    }
    payload.update(overrides)
    return RestoreRequest(**payload)


def test_the_shipped_template_is_a_pod():
    pod = load_template()
    assert pod["kind"] == "Pod"
    assert [c["name"] for c in pod["spec"]["containers"]] == ["vscode", "trainer"]


def test_patches_identity_node_and_archive():
    pod = build_manifest(request(node="gpu-3"))

    assert pod["metadata"]["name"] == "vscode-split-restored"
    assert pod["metadata"]["namespace"] == "anhvt"
    assert pod["spec"]["nodeSelector"]["kubernetes.io/hostname"] == "gpu-3"
    assert pod["metadata"]["annotations"][RESTORE_ANNOTATION_PREFIX + "trainer"] == ARCHIVE


def test_drops_the_templates_own_restore_annotation():
    """The template carries the archive of whatever was restored last."""
    stale = load_template()["metadata"]["annotations"]
    assert any(key.startswith(RESTORE_ANNOTATION_PREFIX) for key in stale)

    pod = build_manifest(request(container="trainer"))
    restore_keys = [k for k in pod["metadata"]["annotations"] if k.startswith(RESTORE_ANNOTATION_PREFIX)]

    assert restore_keys == [RESTORE_ANNOTATION_PREFIX + "trainer"]


def test_keeps_annotations_that_are_not_about_restoring():
    pod = build_manifest(request())

    assert pod["metadata"]["annotations"]["cluster-autoscaler.kubernetes.io/safe-to-evict"] == "false"


def test_optional_overrides_touch_only_their_own_field():
    pod = build_manifest(request(image="registry/img:2", resource_claim_template="vscode-gpu-hami-5090"))

    trainer = [c for c in pod["spec"]["containers"] if c["name"] == "trainer"][0]
    editor = [c for c in pod["spec"]["containers"] if c["name"] == "vscode"][0]
    assert trainer["image"] == "registry/img:2"
    # The editor is not what gets restored, so its image is left alone.
    assert editor["image"] == load_template()["spec"]["containers"][0]["image"]
    assert pod["spec"]["resourceClaims"][0]["resourceClaimTemplateName"] == "vscode-gpu-hami-5090"


def test_defaults_leave_the_template_values_in_place():
    pod = build_manifest(request())
    template = load_template()

    trainer = [c for c in pod["spec"]["containers"] if c["name"] == "trainer"][0]
    assert trainer["image"] == [c for c in template["spec"]["containers"] if c["name"] == "trainer"][0]["image"]
    assert pod["spec"]["resourceClaims"] == template["spec"]["resourceClaims"]
    assert pod["spec"]["volumes"] == template["spec"]["volumes"]
    assert pod["spec"]["initContainers"] == template["spec"]["initContainers"]


def test_a_container_the_template_does_not_have_is_refused():
    with pytest.raises(JobFailure) as failure:
        build_manifest(request(container="worker"))

    assert "no container named 'worker'" in str(failure.value)
    assert "vscode, trainer" in str(failure.value)


def test_a_claim_override_without_claims_is_refused(tmp_path):
    source = yaml.safe_load(TEMPLATE_PATH.read_text())
    del source["spec"]["resourceClaims"]
    for container in source["spec"]["containers"]:
        container.get("resources", {}).pop("claims", None)
    path = tmp_path / "no-claims.yaml"
    path.write_text(yaml.safe_dump(source))

    with pytest.raises(JobFailure) as failure:
        build_manifest(request(resource_claim_template="x"), template=path)

    assert "declares no resourceClaims" in str(failure.value)


def test_a_template_that_is_not_a_pod_is_refused(tmp_path):
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump({"kind": "Deployment", "metadata": {"name": "x"}}))

    with pytest.raises(JobFailure) as failure:
        build_manifest(request(), template=path)

    assert "is not a Pod manifest" in str(failure.value)


def test_a_missing_template_is_refused(tmp_path):
    with pytest.raises(JobFailure) as failure:
        build_manifest(request(), template=tmp_path / "nowhere.yaml")

    assert "cannot read the restore template" in str(failure.value)
