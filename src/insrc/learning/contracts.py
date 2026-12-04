"""Immutable artifacts for knowledge computation; artifacts never grant publication."""

import re
from dataclasses import dataclass
from typing import Any, ClassVar, cast

from insrc.domain.codec import Contract, require, strict_json
from insrc.knowledge.contracts import canonical, digest


class LearningContract(Contract):
    schema_version: ClassVar[str] = "insrc.learning/v1"


@dataclass(frozen=True, kw_only=True)
class SampleFeedback(LearningContract):
    external_task_id: str
    role: str
    text: str
    source_ref: str

    def validate(self) -> None:
        require(
            self.role in {"training_reference", "user_feedback"},
            "Feedback role is not authorized for accumulation",
        )
        require(
            bool(self.external_task_id.strip()) and len(self.external_task_id.encode()) <= 2048,
            "Feedback task ID",
        )
        require(bool(self.text.strip()) and len(self.text.encode()) <= 16384, "Feedback text limit")
        require(
            bool(self.source_ref.strip()) and len(self.source_ref.encode()) <= 2048,
            "Feedback source required",
        )


def sha(value: str) -> None:
    require(re.fullmatch(r"[0-9a-f]{64}", value) is not None, "Invalid learning content digest")


@dataclass(frozen=True, kw_only=True)
class KnowledgeArtifact(LearningContract):
    artifact_id: str
    kind: str
    body_json: str
    parents: tuple[str, ...] = ()

    def validate(self) -> None:
        require(
            re.fullmatch(r"[a-z][a-z0-9-]{0,63}", self.kind) is not None, "Invalid artifact kind"
        )
        body = strict_json(self.body_json, 1024 * 1024)
        require(
            type(body) is dict and canonical(body) == self.body_json, "Noncanonical artifact body"
        )
        require(
            len(self.parents) <= 128 and len(set(self.parents)) == len(self.parents),
            "Artifact parent limit or duplicates",
        )
        for parent in self.parents:
            sha(parent)
        sha(self.artifact_id)
        require(
            self.artifact_id
            == digest(
                {"kind": self.kind, "body_json": self.body_json, "parents": list(self.parents)}
            ),
            "Artifact digest mismatch",
        )


def artifact_body(artifact: KnowledgeArtifact) -> dict[str, Any]:
    """Parse the already-validated artifact object into a fresh mutable view.

    Retain strict JSON limits and avoid caching a shared dictionary: callers may
    modify their local view without altering another reader or the stored body.
    """
    return cast(dict[str, Any], strict_json(artifact.body_json))


def make_artifact(
    kind: str, body: dict[str, object], parents: tuple[str, ...] = ()
) -> KnowledgeArtifact:
    encoded = canonical(body)
    return KnowledgeArtifact(
        artifact_id=digest({"kind": kind, "body_json": encoded, "parents": list(parents)}),
        kind=kind,
        body_json=encoded,
        parents=parents,
    )
