"""Request and response shapes.

Everything the caller has to know about a round of checkpoint/restore travels
through these models: what to act on, and what a job looks like while it runs.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

# The kubelet gives up on a dump of its own accord, and fluidcr-ctrl waits 300s
# for the ranks to park. The defaults sit just above both, so what comes back is
# the tool's own report rather than a call this API killed first.
DEFAULT_PAUSE_TIMEOUT = 330
DEFAULT_CHECKPOINT_TIMEOUT = 600
DEFAULT_RESTORE_TIMEOUT = 300


class CheckpointRequest(BaseModel):
    """Pause a training job and have the kubelet dump its container."""

    namespace: str = Field(..., min_length=1)
    pod: str = Field(..., min_length=1)
    container: str = Field("trainer", min_length=1)

    # False leaves the job parked on its lock, which is the state the archive
    # describes: the next round can retry the dump against the same state.
    resume_after_checkpoint: bool = False

    pause_timeout: int = Field(DEFAULT_PAUSE_TIMEOUT, ge=1, le=3600)
    checkpoint_timeout: int = Field(DEFAULT_CHECKPOINT_TIMEOUT, ge=1, le=3600)


class RestoreRequest(BaseModel):
    """Recreate a container from an archive the kubelet wrote."""

    namespace: str = Field(..., min_length=1)
    pod: str = Field(..., min_length=1)
    container: str = Field("trainer", min_length=1)

    # Both of these are the caller's to supply: this API keeps no record of
    # earlier checkpoints, and the archive only exists on the node that wrote it.
    checkpoint_path: str = Field(..., min_length=1)
    node: str = Field(..., min_length=1)

    resume_after_restore: bool = False
    restore_timeout: int = Field(DEFAULT_RESTORE_TIMEOUT, ge=1, le=3600)

    # Overrides for the two template fields that a different GPU or a rebuilt
    # image changes. Everything else is fixed in templates/restore-pod.yaml.
    resource_claim_template: Optional[str] = None
    image: Optional[str] = None

    @field_validator("checkpoint_path")
    @classmethod
    def _archive_path(cls, value: str) -> str:
        """Reject a path the kubelet could not have written.

        The mistake this catches is a caller passing the archive's basename, or
        a path relative to their own shell. Both apply cleanly and then leave
        CRI-O to fail the pod minutes later with a message about a missing file.
        """
        if not value.startswith("/"):
            raise ValueError("checkpoint_path must be an absolute path on the node")
        if not value.endswith(".tar"):
            raise ValueError("checkpoint_path must point at a .tar archive")
        return value


class StepView(BaseModel):
    """One command a job ran, with what it printed."""

    name: str
    command: str
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    note: Optional[str] = None
    started_at: str
    finished_at: Optional[str] = None


class JobView(BaseModel):
    """A job as the caller polls it."""

    job_id: str
    kind: str
    phase: str
    target: str
    steps: List[StepView] = []
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str
    finished_at: Optional[str] = None


class JobCreated(BaseModel):
    """The 202 answer: where to watch the job that was just started."""

    job_id: str
    kind: str
    phase: str
    href: str
