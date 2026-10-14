"""Test deploy/ml-platform, the plain manifests the ml-platform deploys with GitOps.

The archive-stager's script is embedded in a ConfigMap there so the directory
needs no generator; these tests keep that copy identical to
deploy/archive-stager/archive_stager.py (which tests/test_archive_stager.py
covers), and keep the names the workloads reference in step with the objects
the directory creates.

    pytest tests/test_ml_platform_manifests.py
"""

import glob
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "deploy", "ml-platform")


def _docs():
    docs = []
    for path in sorted(glob.glob(os.path.join(DIR, "*.yaml"))):
        with open(path, encoding="utf-8") as f:
            docs.extend(d for d in yaml.safe_load_all(f) if d)
    return docs


def _find(docs, kind, name):
    return next(d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name)


def test_embedded_stager_script_matches_the_source():
    with open(os.path.join(ROOT, "deploy", "archive-stager", "archive_stager.py"), encoding="utf-8") as f:
        source = f.read()
    configmap = _find(_docs(), "ConfigMap", "fluidcr-archive-stager")
    assert configmap["data"]["archive_stager.py"] == source


def test_referenced_secrets_and_configmap_exist():
    docs = _docs()
    secrets = {d["metadata"]["name"] for d in docs if d["kind"] == "Secret"}
    configmaps = {d["metadata"]["name"] for d in docs if d["kind"] == "ConfigMap"}

    for kind, name in (("Deployment", "fluidcr-api"), ("DaemonSet", "fluidcr-archive-stager")):
        spec = _find(docs, kind, name)["spec"]["template"]["spec"]
        for container in spec["containers"]:
            for env in container.get("env", []):
                ref = (env.get("valueFrom") or {}).get("secretKeyRef")
                if ref:
                    assert ref["name"] in secrets, (name, ref)
        for volume in spec.get("volumes", []):
            if "configMap" in volume:
                assert volume["configMap"]["name"] in configmaps, (name, volume)


def test_everything_namespaced_lives_in_fluidcr_system_except_the_kernel_rbac():
    for doc in _docs():
        namespace = doc["metadata"].get("namespace")
        if doc["kind"] in ("Namespace", "ClusterRole", "ClusterRoleBinding"):
            assert namespace is None
        elif doc["kind"] in ("Role", "RoleBinding"):
            assert namespace == "enterprise-gateway"
        else:
            assert namespace == "fluidcr-system", doc["metadata"]["name"]


def test_storage_mount_serves_the_stagers_host_path_on_the_same_nodes():
    docs = _docs()
    mount = _find(docs, "DaemonSet", "fluidcr-checkpoint-storage-mount")["spec"]["template"]["spec"]
    stager = _find(docs, "DaemonSet", "fluidcr-archive-stager")["spec"]["template"]["spec"]

    storage = next(v for v in stager["volumes"] if v["name"] == "storage")["hostPath"]["path"]
    container = mount["containers"][0]
    assert f"MNT={storage}" in container["args"][0]
    assert storage in " ".join(container["readinessProbe"]["exec"]["command"])

    # The mount has to be the node's own, not the pod's.
    assert mount["hostPID"] is True and container["securityContext"]["privileged"] is True
    assert "nsenter -t 1 -m" in container["args"][0]

    assert mount["affinity"] == stager["affinity"]
    assert mount["tolerations"] == stager["tolerations"]

    configmap = _find(docs, "ConfigMap", container["envFrom"][0]["configMapRef"]["name"])
    assert {"NFS_SERVER", "NFS_EXPORT", "NFS_OPTIONS"} <= set(configmap["data"])
