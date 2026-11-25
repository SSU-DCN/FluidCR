"""
fluidcr.kubeflow -- Checkpoint and restore of Kubeflow Trainer v2 TrainJobs.

Runs outside the cluster's pods, next to ``kubectl`` (it calls ``kubectl`` and
needs nothing else). Inside the pods FluidCR runs as usual: the TrainJob's
runtime starts ``fluidcr-launcher torchrun ...`` on every node (see
examples/fluidcr-kubeflow/trainer/).

A TrainJob's node pods belong to Jobs of a JobSet, so a pod restored by hand
would be fought by the Job controller. The restore goes through the TrainJob
instead:

1. ``checkpoint``: every node pod is asked to checkpoint (``fluidcr-ctrl``);
   the ranks save and exit, each launcher parks at its lock; each container is
   then dumped by the kubelet (CRIU). The archives, their nodes and the saved
   steps are recorded in an annotation of the TrainJob.
2. ``restore``: the TrainJob is suspended (the Job controller deletes the
   pods), a runtime patch adds a scheduling gate to the node pods, and the
   TrainJob is resumed. The Jobs create their pods held by the gate; each pod
   gets the restore annotation for the archive of its node index (and a node)
   before the gate is removed, so CRI-O restores it instead of starting it.
   The launchers are then released and the ranks resume from their files.

Modules:

* :mod:`fluidcr.kubeflow.kube` -- ``kubectl`` calls.
* :mod:`fluidcr.kubeflow.trainjob` -- TrainJob, JobSet and node-pod operations.
* :mod:`fluidcr.kubeflow.archives` -- moving archives between nodes.
* :mod:`fluidcr.kubeflow.cr` -- the checkpoint and restore procedures.
* :mod:`fluidcr.kubeflow.cli` -- the ``fluidcr-kubeflow`` command.
"""
