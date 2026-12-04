"""Bounded TOML configuration and JSON requests; no credential discovery."""

import math
import tomllib
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast, get_args, get_origin, get_type_hints
from uuid import UUID

from insrc.adapters.config import AdapterConfig, load_config
from insrc.adapters.interaction import LEGACY
from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import Contract, ContractError, require, strict_json, to_data
from insrc.evaluation.application import read_judges
from insrc.evaluation.judge import JudgeConfig
from insrc.experiments.usage_audit import USAGE_AUDIT_PROFILE
from insrc.knowledge.contracts import canonical
from insrc.learning.accumulation import AccumulationPolicy, validate_caption_observer_timeout
from insrc.learning.budget import GenerationBudget
from insrc.learning.caption_cache import validate_caption_cache_profile
from insrc.learning.contracts import SampleFeedback, sha
from insrc.learning.embeddings import EmbeddingConfig
from insrc.learning.experience import CRITIQUE_REFERENCE_PROFILES
from insrc.learning.feedback_prompts import FEEDBACK_PROFILES
from insrc.learning.generation import OpenAITextGateway
from insrc.learning.generation_correction import REWRITE_PROFILES
from insrc.learning.global_skill import SKILL_BUILD_PROFILE
from insrc.learning.maintenance import (
    MaintenancePolicy,
    MaintenancePolicyV2,
    MaintenancePolicyV3,
    MaintenancePolicyV4,
    MaintenanceTrigger,
)
from insrc.learning.maintenance_prompts import (
    MAINTENANCE_PROFILE,
    MAINTENANCE_PROFILE_V3,
    MAINTENANCE_PROFILE_V4,
    SEMANTIC_PUBLICATION_PROFILE,
    maintenance_binding,
)
from insrc.learning.mutation import (
    ConservativeSemanticGate,
    SemanticMaintenanceGate,
    TextGatePolicy,
)
from insrc.learning.output_protocol import OUTPUT_PROFILE
from insrc.learning.reading import ReadingPolicy, ReadingPolicyV2, ReadingPolicyV3, ReadingPolicyV4
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStoreLimits

T = TypeVar("T", bound=Contract)


def _convert(value: Any, annotation: Any) -> Any:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is types.UnionType:
        if value is None:
            return None
        annotation = next(x for x in args if x is not type(None))
        return _convert(value, annotation)
    if origin is tuple:
        require(type(value) is list, "Expected configuration array")
        return tuple(_convert(item, args[0]) for item in value)
    if isinstance(annotation, type) and issubclass(annotation, Contract):
        return contract_options(annotation, value)
    if annotation is UUID:
        require(type(value) is str, "Expected UUID string")
        return UUID(value)
    return value


def contract_options(cls: type[T], data: Any) -> T:
    require(type(data) is dict, "Configuration section must be object")
    hints = get_type_hints(cls)
    require(set(data) <= set(hints) - {"schema_version"}, "Unknown configuration field")
    return cls(**{name: _convert(value, hints[name]) for name, value in data.items()})


@dataclass(frozen=True)
class WorkflowConfig:
    profile: str
    actor: AdapterConfig | None
    generation: ModelConfig | None
    caption: ModelConfig | None
    embedding: EmbeddingConfig | None
    reading: ReadingPolicy
    accumulation: AccumulationPolicy
    maintenance: MaintenancePolicy
    gate: TextGatePolicy
    generation_budget: GenerationBudget
    step_output_tokens: dict[str, int]
    generation_timeout_seconds: float = 30.0
    caption_timeout_seconds: float = 30.0
    structured_json: bool = False
    learning_store_limits: LearningStoreLimits = LearningStoreLimits()
    feedback_profile: str | None = None
    training_judge: JudgeConfig | None = None
    knowledge_output_profile: str | None = None
    maintenance_prompt_profile: str | None = None
    learning_retry: LearningRetryPolicy | None = None
    caption_observer_timeout_seconds: float | None = None
    critique_reference_profile: str | None = None
    rewrite_contract_profile: str | None = None
    experiment_usage_audit_profile: str | None = None
    experiment_skill_build_profile: str | None = None
    caption_cache_profile: str | None = None

    def manifest(self) -> dict[str, Any]:
        require(self.feedback_profile in (None, *FEEDBACK_PROFILES), "Workflow feedback profile")
        require(
            self.experiment_skill_build_profile in {None, SKILL_BUILD_PROFILE}
            and (
                self.experiment_skill_build_profile is None
                or self.accumulation.produce_skill
                and not self.accumulation.skill_policy.force_refine
                and not self.accumulation.skill_policy.final_batch
            ),
            "Global Skill build requires enabled Skill and size-only refinement",
        )
        require(
            self.experiment_usage_audit_profile is None
            or type(self.experiment_usage_audit_profile) is str
            and self.experiment_usage_audit_profile == USAGE_AUDIT_PROFILE,
            "Invalid experiment usage audit profile",
        )
        validate_caption_observer_timeout(self.caption_observer_timeout_seconds, self.accumulation)
        validate_caption_cache_profile(self.caption_cache_profile)
        require(
            self.critique_reference_profile in {None, *CRITIQUE_REFERENCE_PROFILES}
            and (self.critique_reference_profile is None or self.learning_retry is not None),
            "Invalid critique reference correction profile",
        )
        require(
            self.rewrite_contract_profile in {None, *REWRITE_PROFILES}
            and (self.rewrite_contract_profile is None or self.learning_retry is not None),
            "Invalid rewrite contract correction profile",
        )
        # Storage capacity is deployment policy, not task input. Enlarging a full
        # store must permit the same operation to resume with all prior spending.
        return {
            "schema_version": "insrc.workflow-config/v1",
            "profile": self.profile,
            "actor": {
                "model": to_data(self.actor.model),
                "run": to_data(self.actor.run),
                "tools": to_data(self.actor.tools) if self.actor.tools else None,
                **(
                    {"interaction_profile": self.actor.interaction_profile}
                    if self.actor.interaction_profile != LEGACY
                    else {}
                ),
            }
            if self.actor
            else None,
            **{
                key: to_data(value) if value is not None else None
                for key, value in {
                    "generation": self.generation,
                    "caption": self.caption,
                    "embedding": self.embedding,
                    "reading": self.reading,
                    "accumulation": self.accumulation,
                    "maintenance": self.maintenance,
                    "gate": self.gate,
                    "generation_budget": self.generation_budget,
                }.items()
            },
            "step_output_tokens": self.step_output_tokens,
            "generation_timeout_seconds": self.generation_timeout_seconds,
            "caption_timeout_seconds": self.caption_timeout_seconds,
            "structured_json": self.structured_json,
            **({"feedback_profile": self.feedback_profile} if self.feedback_profile else {}),
            **({"training_judge": to_data(self.training_judge)} if self.training_judge else {}),
            **(
                {"knowledge_output_profile": self.knowledge_output_profile}
                if self.knowledge_output_profile
                else {}
            ),
            **(
                {"maintenance_prompt_profile": self.maintenance_prompt_profile}
                if self.maintenance_prompt_profile
                else {}
            ),
            **({"learning_retry": to_data(self.learning_retry)} if self.learning_retry else {}),
            **(
                {"caption_observer_timeout_seconds": self.caption_observer_timeout_seconds}
                if self.caption_observer_timeout_seconds is not None
                else {}
            ),
            **(
                {"critique_reference_profile": self.critique_reference_profile}
                if self.critique_reference_profile
                else {}
            ),
            **(
                {"rewrite_contract_profile": self.rewrite_contract_profile}
                if self.rewrite_contract_profile
                else {}
            ),
            **(
                {"experiment_usage_audit_profile": self.experiment_usage_audit_profile}
                if self.experiment_usage_audit_profile
                else {}
            ),
            **(
                {"experiment_skill_build_profile": self.experiment_skill_build_profile}
                if self.experiment_skill_build_profile
                else {}
            ),
            **(
                {"caption_cache_profile": self.caption_cache_profile}
                if self.caption_cache_profile
                else {}
            ),
        }


def load_workflow_config(path: Path) -> WorkflowConfig:
    try:
        with path.open("rb") as stream:
            raw = stream.read(65537)
        require(len(raw) <= 65536, "Workflow configuration byte limit")
        data = tomllib.loads(raw.decode("utf-8"))
        require(
            set(data)
            <= {
                "workflow",
                "generation",
                "caption",
                "embedding",
                "reading",
                "accumulation",
                "maintenance",
                "gate",
                "generation_budget",
                "step_output_tokens",
                "learning_store",
                "learning_retry",
            }
            and "workflow" in data,
            "Unknown workflow section",
        )
        head = data["workflow"]
        require(
            type(head) is dict
            and set(head)
            <= {
                "profile",
                "actor_config",
                "generation_timeout_seconds",
                "caption_timeout_seconds",
                "caption_observer_timeout_seconds",
                "critique_reference_profile",
                "rewrite_contract_profile",
                "experiment_usage_audit_profile",
                "experiment_skill_build_profile",
                "caption_cache_profile",
                "structured_json",
                "feedback_profile",
                "training_judge_config",
                "knowledge_output_profile",
                "maintenance_prompt_profile",
            },
            "Workflow header",
        )
        profile = head["profile"]
        require(profile in {"fixture", "openai"}, "Workflow profile")
        generation_timeout = head.get("generation_timeout_seconds", 30.0)
        caption_timeout = head.get("caption_timeout_seconds", generation_timeout)
        caption_observer_timeout = head.get("caption_observer_timeout_seconds")
        critique_reference_profile = head.get("critique_reference_profile")
        rewrite_contract_profile = head.get("rewrite_contract_profile")
        usage_audit_profile = head.get("experiment_usage_audit_profile")
        skill_build_profile = head.get("experiment_skill_build_profile")
        caption_cache_profile = head.get("caption_cache_profile")
        require(skill_build_profile in {None, SKILL_BUILD_PROFILE}, "Skill build profile")
        validate_caption_cache_profile(caption_cache_profile)
        require(
            usage_audit_profile is None
            or type(usage_audit_profile) is str
            and usage_audit_profile == USAGE_AUDIT_PROFILE,
            "Workflow experiment usage audit profile",
        )
        require(
            rewrite_contract_profile in {None, *REWRITE_PROFILES}
            and (rewrite_contract_profile is None or "learning_retry" in data),
            "Workflow rewrite contract correction profile",
        )
        require(
            critique_reference_profile in {None, *CRITIQUE_REFERENCE_PROFILES}
            and (critique_reference_profile is None or "learning_retry" in data),
            "Workflow critique reference correction profile",
        )
        structured_json = head.get("structured_json", False)
        require(type(structured_json) is bool, "Structured JSON must be boolean")
        feedback_profile = head.get("feedback_profile")
        require(feedback_profile in (None, *FEEDBACK_PROFILES), "Workflow feedback profile")
        output_profile = head.get("knowledge_output_profile")
        require(output_profile in {None, OUTPUT_PROFILE}, "Workflow knowledge output profile")
        maintenance_profile = head.get("maintenance_prompt_profile")
        require(
            maintenance_profile
            in {
                None,
                MAINTENANCE_PROFILE,
                MAINTENANCE_PROFILE_V3,
                MAINTENANCE_PROFILE_V4,
                SEMANTIC_PUBLICATION_PROFILE,
            },
            "Workflow maintenance prompt profile",
        )
        training_judge = None
        if "training_judge_config" in head:
            require(type(head["training_judge_config"]) is str, "Training judge configuration path")
            judges = read_judges(path.parent / head["training_judge_config"])
            require(len(judges) == 1, "Training assessment requires exactly one explicit judge")
            training_judge = judges[0]
            require(
                profile != "fixture" or training_judge.kind == "exact",
                "Fixture judge must be local",
            )
        require(type(data.get("reading", {})) is dict, "Reading configuration object")
        reading_options = dict(data.get("reading", {}))
        reading_profile = reading_options.pop("profile", None)
        require(
            reading_profile in {None, "multimodal/v2", "multimodal/v3", "multimodal/v4"},
            "Workflow reading profile",
        )
        reading = contract_options(
            {
                None: ReadingPolicy,
                "multimodal/v2": ReadingPolicyV2,
                "multimodal/v3": ReadingPolicyV3,
                "multimodal/v4": ReadingPolicyV4,
            }[reading_profile],
            reading_options,
        )
        require(type(data.get("gate", {})) is dict, "Gate configuration object")
        gate_options = dict(data.get("gate", {}))
        gate_mode = gate_options.pop("mode", None)
        require(
            gate_mode in {None, "semantic-maintenance/v1", SEMANTIC_PUBLICATION_PROFILE},
            "Workflow maintenance gate mode",
        )
        gate_type = {
            None: TextGatePolicy,
            "semantic-maintenance/v1": SemanticMaintenanceGate,
            SEMANTIC_PUBLICATION_PROFILE: ConservativeSemanticGate,
        }[gate_mode]
        gate = contract_options(gate_type, gate_options)
        if isinstance(gate, ConservativeSemanticGate) or maintenance_profile:
            require(maintenance_profile is not None, "Conservative gate needs its prompt profile")
            maintenance_binding(maintenance_profile, gate)
        for value in (generation_timeout, caption_timeout):
            require(
                type(value) in (int, float) and 1 <= value <= 300 and math.isfinite(value),
                "Workflow generation timeout bound",
            )
        accumulation = contract_options(AccumulationPolicy, data.get("accumulation", {}))
        require(
            skill_build_profile is None
            or accumulation.produce_skill
            and not accumulation.skill_policy.force_refine
            and not accumulation.skill_policy.final_batch,
            "Global Skill build requires enabled Skill and size-only refinement",
        )
        require(type(data.get("maintenance", {})) is dict, "Maintenance configuration object")
        maintenance_options = dict(data.get("maintenance", {}))
        maintenance_policy_profile = maintenance_options.pop("profile", None)
        require(
            maintenance_policy_profile in {None, "xskill-neighborhoods/v3", "xskill-aligned/v4"},
            "Workflow maintenance policy profile",
        )
        aligned_thresholds = {"incremental_min_similarity", "reduce_min_similarity"}
        require(
            maintenance_policy_profile is not None
            or not aligned_thresholds.intersection(maintenance_options),
            "Phase similarity thresholds require an explicit maintenance profile",
        )
        v4_fields = {
            "refine_cross_group_min_similarity",
            "incremental_publish_without_neighbors",
            "refine_min_entries",
        }
        require(
            maintenance_policy_profile == "xskill-aligned/v4"
            or not v4_fields.intersection(maintenance_options),
            "V4 maintenance options require xskill-aligned/v4 profile",
        )
        maintenance = contract_options(
            MaintenancePolicyV4
            if maintenance_policy_profile == "xskill-aligned/v4"
            else MaintenancePolicyV3
            if maintenance_policy_profile == "xskill-neighborhoods/v3"
            else MaintenancePolicyV2
            if {"reduce_max_rounds", "refine_max_rounds"} & set(maintenance_options)
            else MaintenancePolicy,
            maintenance_options,
        )
        validate_caption_observer_timeout(caption_observer_timeout, accumulation)
        actor = None
        generation = caption = embedding = None
        steps = data.get("step_output_tokens", {})
        storage = data.get("learning_store", {})
        require(type(storage) is dict, "Learning store configuration object")
        storage_limits = LearningStoreLimits(**storage)
        if profile == "fixture":
            require(
                not ({"generation", "caption", "embedding", "step_output_tokens"} & set(data))
                and "actor_config" not in head,
                "Fixture cannot configure external adapters",
            )
        else:
            require(type(head.get("actor_config")) is str, "Actor configuration required")
            actor = load_config(path.parent / head["actor_config"])
            generation = contract_options(ModelConfig, data["generation"])
            caption = (
                contract_options(ModelConfig, data["caption"]) if "caption" in data else generation
            )
            embedding = contract_options(EmbeddingConfig, data["embedding"])
            # Construction validates step caps without contacting a provider or reading credentials.
            OpenAITextGateway(
                generation,
                step_output_tokens=steps,
                timeout_seconds=generation_timeout,
                knowledge_output_profile=output_profile,
                maintenance_prompt_profile=maintenance_profile,
                maintenance_gate=gate if maintenance_profile else None,
            )
            OpenAITextGateway(caption, step_output_tokens=steps, timeout_seconds=caption_timeout)
        return WorkflowConfig(
            profile,
            actor,
            generation,
            caption,
            embedding,
            reading,
            accumulation,
            maintenance,
            gate,
            contract_options(
                GenerationBudget,
                data.get(
                    "generation_budget",
                    {
                        "max_calls": 32,
                        "max_reserved_output_tokens": 65536,
                    },
                ),
            ),
            steps,
            float(generation_timeout),
            float(caption_timeout),
            structured_json,
            storage_limits,
            feedback_profile,
            training_judge,
            output_profile,
            maintenance_profile,
            contract_options(LearningRetryPolicy, data["learning_retry"])
            if "learning_retry" in data
            else None,
            float(caption_observer_timeout) if caption_observer_timeout is not None else None,
            critique_reference_profile,
            rewrite_contract_profile,
            usage_audit_profile,
            skill_build_profile,
            caption_cache_profile,
        )
    except (OSError, UnicodeError, ValueError, TypeError, KeyError):
        raise ContractError("Invalid workflow configuration") from None


def load_request(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(262145)
        require(len(raw) <= 262144, "Workflow request byte limit")
        return validate_request(strict_json(raw.decode("utf-8"), 262144))
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError):
        raise ContractError("Invalid workflow request") from None


def validate_request(data: Any) -> dict[str, Any]:
    """Validate an isolated request using the same contract as the file entry point."""
    try:
        require(type(data) is dict, "Workflow request object")
        # Detach nested caller-owned values before adding defaults or awaiting work.
        data = strict_json(canonical(data), 262144)
        require(type(data) is dict, "Workflow request object")
        require(
            data.get("schema_version") == "insrc.workflow-request/v1", "Workflow request version"
        )
        require(
            type(data.get("operation_id")) is str and UUID(data["operation_id"]).int != 0,
            "Workflow operation identity",
        )
        action = data.get("action")
        allowed = {
            "infer": {"question", "external_task_id", "images"},
            "accumulate": {"run_ids", "feedback", "rollout_feedback_ids", "final_batch"},
            "assess-training": {"run_ids", "references", "partition"},
            "maintain": {"candidate_ids", "trigger", "periodic_due"},
            "publish-skill": {"result_id", "decision_ref", "reason"},
            "build-global-skill": {"source_manifest_id"},
            "snapshot": set(),
            "authorize-learning-retry": {
                "kind",
                "logical_operation_id",
                "parent_attempt_id",
                "reason",
            },
        }
        require(type(action) is str and action in allowed, "Workflow action")
        require(
            set(data) <= {"schema_version", "operation_id", "action"} | allowed[action],
            "Unknown workflow request fields",
        )
        if action == "infer":
            for key, limit in (("question", 65536), ("external_task_id", 2048)):
                require(
                    type(data.get(key)) is str
                    and bool(data[key].strip())
                    and len(data[key].encode()) <= limit,
                    "Inference input",
                )
            images = data.setdefault("images", [])
            require(
                type(images) is list
                and len(images) <= 16
                and all(type(x) is str and 0 < len(x) <= 4096 for x in images),
                "Image paths",
            )
        elif action in {"accumulate", "maintain", "assess-training"}:
            key = "candidate_ids" if action == "maintain" else "run_ids"
            ids = data.setdefault(key, [])
            require(
                type(ids) is list
                and len(ids) <= (64 if action == "assess-training" else 128)
                and len(set(ids)) == len(ids)
                and all(type(x) is str and UUID(x).int != 0 for x in ids),
                "Workflow input IDs",
            )
            if action == "accumulate":
                require(bool(ids), "Accumulation needs completed runs")
                feedback = data.setdefault("feedback", [])
                require(type(feedback) is list and len(feedback) <= 16, "Feedback limit")
                for item in feedback:
                    contract_options(SampleFeedback, item)
                if "rollout_feedback_ids" in data:
                    feedback_ids = data["rollout_feedback_ids"]
                    require(
                        type(feedback_ids) is list
                        and len(feedback_ids) <= 64
                        and len(set(feedback_ids)) == len(feedback_ids),
                        "Rollout feedback limit",
                    )
                    for feedback_id in feedback_ids:
                        sha(feedback_id)
                if "final_batch" in data:
                    require(type(data["final_batch"]) is bool, "Final batch must be boolean")
            elif action == "assess-training":
                require(bool(ids), "Training assessment needs runs")
                require(
                    data.get("partition") == "train", "Only training feedback can enter learning"
                )
                references = data.get("references")
                require(
                    type(references) is list and 1 <= len(references) <= 16,
                    "Training references required",
                )
                for item in references:
                    reference = contract_options(SampleFeedback, item)
                    require(
                        reference.role == "training_reference",
                        "Explicit training reference required",
                    )
            else:
                MaintenanceTrigger(
                    kind=data.setdefault("trigger", "explicit"),
                    periodic_due=data.setdefault("periodic_due", False),
                )
        elif action == "authorize-learning-retry":
            require(data.get("kind") in {"generation", "embedding"}, "Learning retry kind")
            require(
                type(data.get("logical_operation_id")) is str
                and UUID(data["logical_operation_id"]).int != 0,
                "Learning logical operation",
            )
            if data["kind"] == "generation":
                require(
                    type(data.get("parent_attempt_id")) is str
                    and UUID(data["parent_attempt_id"]).int != 0,
                    "Learning parent attempt",
                )
            else:
                sha(data["parent_attempt_id"])
            require(
                type(data.get("reason")) is str
                and bool(data["reason"].strip())
                and len(data["reason"].encode()) <= 2048,
                "Explicit learning retry reason",
            )
        elif action == "build-global-skill":
            sha(data["source_manifest_id"])
        elif action == "publish-skill":
            sha(data["result_id"])
            for key in ("decision_ref", "reason"):
                require(
                    type(data.get(key)) is str
                    and bool(data[key].strip())
                    and len(data[key].encode()) <= 2048,
                    "Publication decision required",
                )
        return cast(dict[str, Any], data)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError):
        raise ContractError("Invalid workflow request") from None
