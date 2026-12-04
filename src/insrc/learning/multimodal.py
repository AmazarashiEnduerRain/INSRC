"""Controlled image inputs for accumulation; base64 exists only in the HTTP request."""

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar
from uuid import UUID, uuid5

import httpx

from insrc.adapters.images import (
    MAX_DERIVATIVE_BYTES,
    MAX_IMAGE_BYTES,
    MAX_REQUEST_IMAGES,
    decode,
    derivative,
)
from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.contracts import ArtifactRef, RunContext
from insrc.domain.hashing import sha256_bytes
from insrc.domain.model_io import ImageTransform
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.contracts import LearningContract, sha
from insrc.learning.generation import (
    ACCUMULATION_PROMPT_VERSION,
    ACCUMULATION_PROMPTS,
    OpenAITextGateway,
)
from insrc.learning.generation_correction import (
    REWRITE_PROFILES,
    CorrectableValidationError,
    GenerationCorrectionPolicy,
    request_inputs,
)
from insrc.learning.generation_correction import (
    VERSION as CORRECTION_VERSION,
)
from insrc.learning.mutation import TextGatePolicy
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE,
    READING_IMAGE_RECIPE_V3,
    READING_PROMPT_VERSION,
    READING_PROMPT_VERSION_V3,
    READING_PROMPT_VERSION_V4,
    READING_PROMPTS,
    READING_PROMPTS_V3,
    READING_PROMPTS_V4,
)


@dataclass(frozen=True, kw_only=True)
class MultimodalPolicy(LearningContract):  # 此处的范围均为INSRC的工程设计
    source_byte_limit: ClassVar[int] = 8 * 1024 * 1024
    max_images: int = MAX_REQUEST_IMAGES
    max_image_bytes: int = 8 * 1024 * 1024
    max_total_image_bytes: int = 16 * 1024 * 1024
    max_request_bytes: int = 32 * 1024 * 1024

    def validate(self) -> None:
        require(1 <= self.max_images <= MAX_REQUEST_IMAGES, "Accumulation image count limit")
        require(
            1 <= self.max_image_bytes <= self.source_byte_limit, "Accumulation image byte limit"
        )
        require(1 <= self.max_total_image_bytes <= 16 * 1024 * 1024, "Total image byte limit")
        require(1 <= self.max_request_bytes <= 32 * 1024 * 1024, "Multimodal wire byte limit")


@dataclass(frozen=True, kw_only=True)
class LargeImagePolicy(MultimodalPolicy):
    """Explicit new image policy; old policy identities and validation stay frozen."""

    schema_version: ClassVar[str] = "insrc.learning-images/v2"
    source_byte_limit: ClassVar[int] = MAX_IMAGE_BYTES
    max_image_bytes: int = MAX_IMAGE_BYTES


class RuntimeImageResolver:
    """Resolve only registered images in explicitly supplied runtime stores.

    Source bytes are transmitted without resizing or metadata changes. The existing
    static-image decoder enforces PNG/JPEG/WebP, frame and source pixel/edge limits.
    No arbitrary filenames, network URLs, unregistered blobs or foreign runs resolve.
    """

    def __init__(self, stores: Mapping[UUID, RuntimeStore]) -> None:
        require(1 <= len(stores) <= 128, "Runtime image source limit")
        require(all(isinstance(key, UUID) and key.int != 0 for key in stores), "Invalid image run")
        self._stores = dict(stores)
        self.identity = "runtime-images/v1/" + digest(
            {str(run): to_data(store.identity) for run, store in self._stores.items()}
        )

    def read(self, ref: ArtifactRef, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
        require(ref.run_id in self._stores, "Image run outside declared sources")
        require(0 < ref.byte_size <= max_bytes <= MAX_IMAGE_BYTES, "Image byte limit")
        store = self._stores[ref.run_id]
        require(store.artifact(ref.artifact_id) == ref, "Image registration mismatch")
        with store.files.open_verified(ref) as source:
            data = source.read(max_bytes + 1)
        require(
            len(data) == ref.byte_size and sha256_bytes(data) == ref.sha256,
            "Image content digest/size mismatch",
        )
        image, media_type, size = decode(data)
        image.close()
        require(
            media_type == ref.media_type and size == (ref.width, ref.height),
            "Image metadata/content mismatch",
        )
        return data


class InputImageResolver:
    """Read only the exact ingested inputs of one not-yet-started actor run.

    Reading precedes RunStarted, so the runtime artifact table cannot authorize
    these images yet. The immutable input manifest is the allowlist; bytes still
    come exclusively from verified content-addressed store files. This resolver
    cannot resolve generated images, arbitrary paths, or another run's inputs.
    """

    def __init__(self, context: RunContext, store: RuntimeStore) -> None:
        context = from_data(to_data(context), RunContext)
        require(
            all(
                ref.run_id == context.run_id and ref.action_id is None
                for ref in context.input.images
            ),
            "Foreign or generated reading input image",
        )
        require(
            len({ref.artifact_id for ref in context.input.images}) == len(context.input.images),
            "Duplicate reading input image",
        )
        self._refs = {ref.artifact_id: ref for ref in context.input.images}
        self._store = store
        self._derivatives: dict[UUID, ImageTransform] = {}
        self.identity = "reading-input-images/v1/" + digest(
            {"context": to_data(context), "store": to_data(store.identity)}
        )

    def read(self, ref: ArtifactRef, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
        require(self._refs.get(ref.artifact_id) == ref, "Undeclared reading input image")
        require(0 < ref.byte_size <= max_bytes <= MAX_IMAGE_BYTES, "Image byte limit")
        with self._store.files.open_verified(ref) as source:
            data = source.read(max_bytes + 1)
        require(
            len(data) == ref.byte_size and sha256_bytes(data) == ref.sha256,
            "Image content digest/size mismatch",
        )
        image, media_type, size = decode(data)
        image.close()
        require(
            media_type == ref.media_type and size == (ref.width, ref.height),
            "Image metadata/content mismatch",
        )
        return data

    def transformed(
        self, ref: ArtifactRef, max_bytes: int = MAX_IMAGE_BYTES
    ) -> tuple[ImageTransform, bytes]:
        """Verify the original allowlist, then reuse bounded content-addressed pixels.

        Only new derivative blobs are prepared. No runtime event is written and
        no source image is changed; a read-only store cannot create new blobs.
        The in-memory cache contains at most the declared input reference count.
        """
        self.read(ref, max_bytes)
        saved = self._derivatives.get(ref.artifact_id)
        if saved is None:
            saved = derivative(
                self._store.files,
                ref,
                action_id=uuid5(ref.run_id, "reading/" + READING_IMAGE_RECIPE_V3),
            )
            self._derivatives[ref.artifact_id] = saved
        require(
            saved.original == ref
            and saved.recipe == READING_IMAGE_RECIPE_V3
            and saved.processed.media_type == "image/jpeg"
            and saved.processed.byte_size <= MAX_DERIVATIVE_BYTES,
            "Reading derivative identity mismatch",
        )
        with self._store.files.open_verified(saved.processed) as source:
            data = source.read(MAX_DERIVATIVE_BYTES + 1)
        require(
            len(data) == saved.processed.byte_size and sha256_bytes(data) == saved.processed.sha256,
            "Reading derivative content mismatch",
        )
        return saved, data


def _reading_correction_fields(inputs: dict[str, object]) -> set[str]:
    """Verify the core's existing correction envelope against this exact rewrite input.

    Durable feedback provenance remains the executor's responsibility. This wire
    boundary checks the declared namespace, context, finite error and instruction;
    it does not independently authorize retries or read the knowledge store.
    """
    correction = inputs["generation_correction_context"]
    require(type(correction) is dict, "Reading correction context object required")
    if not isinstance(correction, dict):
        raise AssertionError("unreachable")
    profile = correction.get("profile")
    require(
        type(profile) is str and profile in REWRITE_PROFILES,
        "Unknown reading correction profile",
    )
    policy = GenerationCorrectionPolicy(
        profile=str(profile), context_json=canonical(correction.get("context"))
    )
    expected = request_inputs({}, policy, None)["generation_correction_context"]
    require(correction == expected, "Reading correction instruction/profile mismatch")
    context = strict_json(policy.context_json)
    experiences = inputs.get("experiences")
    require(
        type(experiences) is dict
        and set(experiences) == set(context["allowed_experience_revision_ids"]),
        "Reading correction references differ from supplied Experience keys",
    )
    fields = {"generation_correction_context"}
    if "validation_feedback" not in inputs:
        return fields
    feedback = inputs["validation_feedback"]
    require(
        type(feedback) is dict
        and set(feedback)
        == {
            "artifact_id",
            "version",
            "profile",
            "context_sha256",
            "parent_attempt_id",
            "rejected_result_id",
            "error_code",
            "instruction",
            "details",
            "allowed_experience_revision_ids",
            "snapshot_id",
        },
        "Invalid reading validation feedback fields",
    )
    if not isinstance(feedback, dict):
        raise AssertionError("unreachable")
    require(
        feedback["version"] == CORRECTION_VERSION
        and feedback["profile"] == policy.profile
        and feedback["context_sha256"] == digest(context)
        and feedback["snapshot_id"] == context["snapshot_id"]
        and feedback["allowed_experience_revision_ids"]
        == context["allowed_experience_revision_ids"]
        and feedback["instruction"] == correction["instruction"]
        and type(feedback["error_code"]) is str
        and feedback["error_code"]
        in {"rewrite_reference_outside_input", "invalid_rewrite_contract"},
        "Reading validation feedback context mismatch",
    )
    for name in ("artifact_id", "rejected_result_id"):
        require(type(feedback[name]) is str, "Reading feedback digest must be text")
        sha(feedback[name])
    require(type(feedback["parent_attempt_id"]) is str, "Reading feedback attempt must be text")
    try:
        parent_attempt = UUID(feedback["parent_attempt_id"])
    except ValueError:
        raise ContractError("Invalid reading feedback attempt") from None
    require(
        parent_attempt.int != 0 and str(parent_attempt) == feedback["parent_attempt_id"],
        "Reading feedback attempt must be a canonical non-nil UUID",
    )
    CorrectableValidationError(feedback["error_code"], canonical(feedback["details"]))
    return fields | {"validation_feedback"}


class OpenAIReadingGateway(OpenAITextGateway):
    """Versioned reading: verified originals in v2, bounded derivatives in v3/v4."""

    def __init__(
        self,
        config: ModelConfig,
        resolver: InputImageResolver,
        *,
        policy: MultimodalPolicy | None = None,
        timeout_seconds: float = 30,
        transport: httpx.AsyncBaseTransport | None = None,
        step_output_tokens: dict[str, int] | None = None,
        structured_json: bool = True,
        attempt_telemetry: bool = False,
        image_recipe: str = READING_IMAGE_RECIPE,
        prompt_version: str | None = None,
    ) -> None:
        require(type(structured_json) is bool, "Reading structured JSON flag")
        require(
            type(image_recipe) is str
            and image_recipe in {READING_IMAGE_RECIPE, READING_IMAGE_RECIPE_V3},
            "Unknown reading image recipe",
        )
        require(
            prompt_version in {None, READING_PROMPT_VERSION_V4},
            "Unknown reading prompt version",
        )
        require(
            prompt_version is None or image_recipe == READING_IMAGE_RECIPE_V3,
            "Reading v4 prompts require bounded image derivatives",
        )
        super().__init__(
            config,
            timeout_seconds=timeout_seconds,
            transport=transport,
            step_output_tokens=step_output_tokens,
            attempt_telemetry=attempt_telemetry,
        )
        self.resolver, self.policy = resolver, policy or LargeImagePolicy()
        self.structured_json = structured_json
        self.image_recipe = image_recipe
        bounded = image_recipe == READING_IMAGE_RECIPE_V3
        v4 = prompt_version == READING_PROMPT_VERSION_V4
        self._reading_prompts = (
            READING_PROMPTS_V4 if v4 else READING_PROMPTS_V3 if bounded else READING_PROMPTS
        )
        self._reading_version = (
            READING_PROMPT_VERSION_V4
            if v4
            else READING_PROMPT_VERSION_V3
            if bounded
            else READING_PROMPT_VERSION
        )
        self.max_request_bytes = self.policy.max_request_bytes
        self.identity = (
            "openai-reading-images/v4/"
            if v4
            else "openai-reading-images/v3/"
            if bounded
            else "openai-reading-images/v2/"
        ) + digest(
            {
                "text_gateway": self.identity,
                "resolver": resolver.identity,
                "policy": to_data(self.policy),
                "prompts": self._reading_prompts,
                "version": self._reading_version,
                "image_recipe": image_recipe,
                "structured_json": structured_json,
            }
        )
        self.legacy_identity = None

    def prompt_version(self, operation: str) -> str:
        require(operation in READING_PROMPTS, "Unsupported reading operation")
        return self._reading_version

    def prompt_text(self, operation: str) -> str:
        require(operation in READING_PROMPTS, "Unsupported reading operation")
        return self._reading_prompts[operation]

    def build_body(self, operation: str, inputs_json: str) -> dict[str, object]:
        require(operation in READING_PROMPTS, "Unsupported reading operation")
        inputs = strict_json(inputs_json, 256 * 1024)
        require(type(inputs) is dict, "Reading input object required")
        keys = {"question", "image_refs", "image_mode"}
        if operation in {"rewrite", "adapt"}:
            keys.add("experiences")
        if operation == "adapt":
            keys.add("skill")
        if (
            self.image_recipe == READING_IMAGE_RECIPE_V3
            and operation == "rewrite"
            and "generation_correction_context" in inputs
        ):
            keys |= _reading_correction_fields(inputs)
        require(set(inputs) == keys, "Unexpected reading input fields")
        require(
            type(inputs["question"]) is str and inputs["image_mode"] == self.image_recipe,
            "Invalid reading task or image recipe",
        )
        raw_refs = inputs["image_refs"]
        require(
            type(raw_refs) is list and len(raw_refs) <= self.policy.max_images, "Image count limit"
        )
        refs = tuple(from_data(item, ArtifactRef) for item in raw_refs)
        require(len({ref.artifact_id for ref in refs}) == len(refs), "Duplicate image reference")
        require(
            sum(ref.byte_size for ref in refs) <= self.policy.max_total_image_bytes,
            "Total image byte limit",
        )
        blocks: list[dict[str, object]] = [{"type": "text", "text": inputs_json}]
        transforms: list[dict[str, object]] = []
        processed_bytes = 0
        for ref in refs:
            media_type = ref.media_type
            if self.image_recipe == READING_IMAGE_RECIPE_V3:
                transform, data = self.resolver.transformed(ref, self.policy.max_image_bytes)
                transforms.append(to_data(transform))
                media_type = transform.processed.media_type
                processed_bytes += len(data)
                require(
                    processed_bytes <= self.policy.max_total_image_bytes,
                    "Total processed reading image byte limit",
                )
            else:
                data = self.resolver.read(ref, self.policy.max_image_bytes)
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}",
                    },
                }
            )
        if self.image_recipe == READING_IMAGE_RECIPE_V3:
            blocks.insert(1, {"type": "text", "text": canonical({"image_transforms": transforms})})
        body = self.message_body(operation, blocks)
        if self.structured_json and operation in {"decompose", "rewrite"}:
            body["response_format"] = {"type": "json_object"}
        return body


class OpenAIMultimodalGateway(OpenAITextGateway):
    """Caption the first image or summarize/critique with declared original images.

    Inputs contain image_refs as serialized ArtifactRefs, plus public task/context
    data. TextExecutor persists those refs and their hashes, never generated data URLs.
    Its normal reservation, usage settlement, cache and recovery semantics apply.
    """

    def __init__(
        self,
        config: ModelConfig,
        resolver: RuntimeImageResolver,
        *,
        policy: MultimodalPolicy | None = None,
        timeout_seconds: float = 30,
        transport: httpx.AsyncBaseTransport | None = None,
        step_output_tokens: dict[str, int] | None = None,
        json_operations: tuple[str, ...] = (),
        feedback_profile: str | None = None,
        knowledge_output_profile: str | None = None,
        maintenance_prompt_profile: str | None = None,
        maintenance_gate: TextGatePolicy | None = None,
        attempt_telemetry: bool = False,
    ) -> None:
        super().__init__(
            config,
            timeout_seconds=timeout_seconds,
            transport=transport,
            step_output_tokens=step_output_tokens,
            json_operations=json_operations,
            feedback_profile=feedback_profile,
            knowledge_output_profile=knowledge_output_profile,
            maintenance_prompt_profile=maintenance_prompt_profile,
            maintenance_gate=maintenance_gate,
            attempt_telemetry=attempt_telemetry,
        )
        self.resolver, self.policy = resolver, policy or MultimodalPolicy()
        self.max_request_bytes = self.policy.max_request_bytes
        text_gateway_identity = self.identity
        self.identity = "openai-accumulation-images/v1/" + digest(
            {
                "text_gateway": text_gateway_identity,
                "resolver": resolver.identity,
                "policy": to_data(self.policy),
                "prompts": ACCUMULATION_PROMPTS,
                "version": ACCUMULATION_PROMPT_VERSION,
                "image_recipe": "verified-original-static/v1",
            }
        )
        self.cache_identity = "openai-accumulation-images-cache/v1/" + digest(
            {
                "text_gateway": text_gateway_identity,
                "policy": to_data(self.policy),
                "prompts": ACCUMULATION_PROMPTS,
                "version": ACCUMULATION_PROMPT_VERSION,
                "image_recipe": "verified-original-static/v1",
            }
        )
        self.legacy_identity = None

    def build_body(self, operation: str, inputs_json: str) -> dict[str, object]:
        if operation not in ACCUMULATION_PROMPTS:
            return super().build_body(operation, inputs_json)
        inputs = strict_json(inputs_json, 256 * 1024)
        require(type(inputs) is dict, "Accumulation input object required")
        raw_refs = inputs.get("image_refs", [])
        require(
            type(raw_refs) is list and len(raw_refs) <= self.policy.max_images, "Image count limit"
        )
        refs = tuple(from_data(item, ArtifactRef) for item in raw_refs)
        require(len({ref.artifact_id for ref in refs}) == len(refs), "Duplicate image reference")
        if operation == "caption":
            require(bool(refs), "Caption target image required")
            require(
                all(ref.run_id == refs[0].run_id for ref in refs), "Foreign caption context image"
            )
        require(
            sum(ref.byte_size for ref in refs) <= self.policy.max_total_image_bytes,
            "Total image byte limit",
        )
        blocks: list[dict[str, object]] = [{"type": "text", "text": inputs_json}]
        for ref in refs:
            data = self.resolver.read(ref, self.policy.max_image_bytes)
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{ref.media_type};base64,{base64.b64encode(data).decode('ascii')}",
                    },
                }
            )
        return self.message_body(operation, blocks)
