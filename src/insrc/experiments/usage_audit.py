"""Opt-in, bounded experiment usage evidence; no provider or knowledge mutations."""

from typing import Any, cast
from uuid import UUID, uuid5

from insrc.domain.codec import from_data, require, strict_json
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.store import LearningStore

USAGE_AUDIT_PROFILE = "explicit-usage-reasons/v1"
MAX_PAGE_ROWS = 128
MAX_PAGE_BYTES = 128 * 1024
PAGE_KIND = "experiment-usage-audit-page"
SNAPSHOT_KIND = "experiment-usage-audit-snapshot"


def _pages(
    manifest_id: str, source: dict[str, Any], rows: list[dict[str, Any]]
) -> list[KnowledgeArtifact]:
    pages: list[KnowledgeArtifact] = []
    offset = 0
    while offset < len(rows):
        group: list[dict[str, Any]] = []
        candidate: KnowledgeArtifact | None = None
        parents = (manifest_id, pages[-1].artifact_id) if pages else (manifest_id,)
        for row in rows[offset : offset + MAX_PAGE_ROWS]:
            trial = make_artifact(
                PAGE_KIND,
                {
                    "version": USAGE_AUDIT_PROFILE,
                    "manifest_id": manifest_id,
                    "source_identity": source,
                    "page_index": len(pages),
                    "row_offset": offset,
                    "rows": [*group, row],
                },
                parents,
            )
            if len(trial.body_json.encode("utf-8")) > MAX_PAGE_BYTES:
                break
            candidate = trial
            group.append(row)
        require(candidate is not None, "Usage audit row exceeds page limit")
        pages.append(cast(KnowledgeArtifact, candidate))
        offset += len(group)
    return pages


def persist_usage_audit(
    runtime: RuntimeStore, learning: LearningStore, *, manifest_id: str
) -> dict[str, Any]:
    """Collect the bound experiment's owned suffix and retain a stable audit snapshot.

    The caller cannot supply usage, source IDs, fixture flags or summary hashes. New
    evidence produces a new snapshot; replay of unchanged evidence reuses every artifact.
    Audit/report artifacts never enter the call ledger, so its own writes cannot grow it.
    """
    # WorkflowConfig imports the profile constant. Keep its dependent manifest and usage
    # imports local rather than introducing a configuration/application import cycle.
    from insrc.experiments.manifest import NAMESPACE, ExperimentManifest
    from insrc.experiments.usage import experiment_usage

    frozen = learning.artifact(manifest_id)
    require(frozen.kind == "experiment-manifest", "Expected experiment manifest")
    manifest = from_data(artifact_body(frozen), ExperimentManifest)
    require(
        learning.binding(uuid5(NAMESPACE, "experiment-store/v1")) == frozen,
        "Usage audit requires the bound experiment manifest",
    )
    config = strict_json(manifest.workflow_config_json)
    require(
        config.get("experiment_usage_audit_profile") == USAGE_AUDIT_PROFILE,
        "Experiment usage audit profile is not frozen",
    )
    artifacts = learning.artifacts_since(manifest_id)
    run_ids = tuple(
        UUID(artifact_body(item)["request"]["operation_id"])
        for item in artifacts
        if item.kind == "workflow-input" and artifact_body(item)["request"]["action"] == "infer"
    )
    usage = experiment_usage(
        runtime,
        learning,
        run_ids=run_ids,
        learning_artifact_ids=tuple(item.artifact_id for item in artifacts),
        fixture=config["profile"] == "fixture",
        usage_audit_profile=USAGE_AUDIT_PROFILE,
    )
    rows = usage.pop("call_rows")
    source = {"manifest_id": manifest_id, **usage["audit_source_identity"]}
    pages = _pages(manifest_id, source, rows)
    tail = pages[-1].artifact_id if pages else None
    summary = {
        "page_count": len(pages),
        "row_count": len(rows),
        "tail_page_id": tail,
        "rows_sha256": digest(rows),
        "summary_sha256": digest(usage),
    }
    snapshot = make_artifact(
        SNAPSHOT_KIND,
        {
            "version": USAGE_AUDIT_PROFILE,
            "manifest_id": manifest_id,
            "source_identity": source,
            **summary,
        },
        (manifest_id, tail) if tail else (manifest_id,),
    )
    # Validate all bounded pages before the first write. LearningStore.put is content
    # addressed and durable, including a crash between the last page and the snapshot.
    for page in pages:
        learning.put(page)
    learning.put(snapshot)
    return {
        **usage,
        "usage_audit": {
            "profile": USAGE_AUDIT_PROFILE,
            "snapshot_id": snapshot.artifact_id,
            **summary,
        },
    }
