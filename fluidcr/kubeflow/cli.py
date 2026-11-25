"""``fluidcr-kubeflow``: checkpoint and restore Kubeflow Trainer TrainJobs.

  fluidcr-kubeflow checkpoint <trainjob>            park, dump every node pod, record the archives
  fluidcr-kubeflow restore <trainjob> [--to NODE]   recreate the node pods from the archives
  fluidcr-kubeflow migrate <trainjob> [--to NODE]   checkpoint, then restore
  fluidcr-kubeflow resume <trainjob>                let parked pods go on where they are
  fluidcr-kubeflow status <trainjob>                pods, FluidCR state, last checkpoint
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

from fluidcr.kubeflow import cr
from fluidcr.kubeflow.archives import Nodes
from fluidcr.kubeflow.kube import KubeError
from fluidcr.kubeflow.trainjob import TrainJob, TrainJobError


def _pairs(values: Optional[List[str]], what: str) -> Dict[str, str]:
    out = {}
    for value in values or []:
        key, sep, val = value.partition("=")
        if not sep or not key or not val:
            raise SystemExit(f"{what}: expected KEY=VALUE, got {value!r}")
        out[key] = val
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fluidcr-kubeflow", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("trainjob")
    common.add_argument("-n", "--namespace", default=os.environ.get("NAMESPACE", "default"))
    common.add_argument("--replicated-job", default="node",
                        help="ReplicatedJob of the training nodes (default: node)")
    common.add_argument("--container", default="node",
                        help="container that runs fluidcr-launcher (default: node)")
    common.add_argument("--timeout", type=float, default=600)

    moving = argparse.ArgumentParser(add_help=False)
    moving.add_argument("--to", help="restore every node pod on this node")
    moving.add_argument("--place", action="append", metavar="POD=NODE",
                        help="node for one pod, by node index or pod hostname (repeatable)")
    moving.add_argument("--ssh", default=os.environ.get("FLUIDCR_SSH", "ssh"),
                        help='ssh command for archive copies, e.g. "sshpass -e ssh"')
    moving.add_argument("--ssh-host", action="append", metavar="NODE=DEST",
                        help="ssh destination of a node, e.g. gpu-3=ubuntu@192.168.40.209")
    moving.add_argument("--sudo", action="append", metavar="NODE=CMD",
                        help='how to read root files on a node (default "sudo -n"; NODE may be *)')
    moving.add_argument("--no-resume", action="store_true",
                        help="leave the restored launchers parked")

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("checkpoint", parents=[common], help="park and dump the node pods")
    sub.add_parser("restore", parents=[common, moving], help="recreate the node pods from the archives")
    sub.add_parser("migrate", parents=[common, moving], help="checkpoint, then restore")
    sub.add_parser("resume", parents=[common], help="let parked pods go on in place")
    sub.add_parser("status", parents=[common], help="pods, FluidCR state and last checkpoint")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    tj = TrainJob(args.trainjob, args.namespace, replicated_job=args.replicated_job,
                  container=args.container)
    try:
        if args.cmd == "checkpoint":
            cr.checkpoint(tj, timeout=args.timeout)
        elif args.cmd == "resume":
            cr.resume_in_place(tj)
        elif args.cmd == "status":
            _status(tj)
        else:
            nodes = Nodes(ssh=args.ssh, hosts=_pairs(args.ssh_host, "--ssh-host"),
                          sudo=_pairs(args.sudo, "--sudo"))
            if args.cmd == "migrate":
                cr.checkpoint(tj, timeout=args.timeout)
            cr.restore(tj, nodes=nodes, to=args.to, place=_pairs(args.place, "--place"),
                       resume=not args.no_resume, timeout=args.timeout)
    except (TrainJobError, KubeError, RuntimeError) as exc:
        print(f"fluidcr-kubeflow: {exc}", file=sys.stderr)
        return 1
    return 0


def _status(tj: TrainJob) -> None:
    out = {"trainjob": tj.name, "suspended": tj.suspended(), "pods": []}
    for pod in tj.node_pods():
        entry = {"pod": pod.name, "hostname": pod.hostname, "index": pod.index,
                 "node": pod.node, "phase": pod.phase, "gated": pod.gated}
        if pod.phase == "Running":
            try:
                status = cr.pod_status(tj, pod.name)
                entry.update(parked=status.get("own_lock"), saved_steps=cr.saved_steps(status),
                             gpu_holders=len(status.get("gpu_holders") or []))
            except KubeError as exc:
                entry["error"] = str(exc)
        out["pods"].append(entry)
    out["checkpoint"] = tj.load_plan()
    print(json.dumps(out, indent=2))


def main_cli() -> int:
    return main()


if __name__ == "__main__":
    sys.exit(main())
