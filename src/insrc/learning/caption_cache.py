"""Versioned opt-in auditable caption cache key builder without mutating legacy identity."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from insrc.domain.codec import from_data, require
from insrc.domain.contracts import ArtifactRef
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import sha

if TYPE_CHECKING:
    from insrc.learning.generation import TextGateway

CAPTION_CACHE_PROFILE = "content-context/v1"
CAPTION_CACHE_PROFILES = (CAPTION_CACHE_PROFILE,)


def validate_caption_cache_profile(profile: str | None) -> None:
    """Validate optional explicit caption cache profile without enabling implicit defaults."""
    require(
        profile is None or type(profile) is str and profile in CAPTION_CACHE_PROFILES,
        "Unknown caption cache profile",
    )


def caption_cache_key(
    *,
    question: str,
    image_refs: Sequence[Mapping[str, Any]],
    gateway: "TextGateway",
    prompt_version: str,
    prompt_sha256: str,
    output_limit: int,
) -> str:
    """Build deterministic content+context caption key excluding per-run/trajectory IDs.

    The key binds question text, ordered physical image descriptors (target image plus
    original context images from the same run), normalized gateway cache identity
    (stripping transient RuntimeImageResolver run-sets while preserving model/policy),
    caption prompt version/digest, and step output token ceiling.
    """
    require(type(question) is str, "Caption question must be text")
    require(bool(image_refs), "Caption cache key requires at least one image ref")
    require(
        type(prompt_version) is str and bool(prompt_version.strip()),
        "Caption prompt version required",
    )
    sha(prompt_sha256)
    require(
        type(output_limit) is int and 1 <= output_limit <= 32768,
        "Caption output limit out of bounds",
    )
    refs = tuple(from_data(dict(item), ArtifactRef) for item in image_refs)
    require(
        all(ref.media_type.startswith("image/") for ref in refs),
        "Caption cache requires image artifacts",
    )
    descriptors = [
        {
            "sha256": ref.sha256,
            "media_type": ref.media_type,
            "byte_size": ref.byte_size,
            "width": ref.width,
            "height": ref.height,
        }
        for ref in refs
    ]
    gateway_cache_identity = str(getattr(gateway, "cache_identity", gateway.identity))
    require(bool(gateway_cache_identity.strip()), "Caption gateway identity required")
    return digest(
        {
            "profile": CAPTION_CACHE_PROFILE,
            "operation": "caption",
            "question": question,
            "target_image": descriptors[0],
            "original_context_images": descriptors[1:],
            "gateway_cache_identity": gateway_cache_identity,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "output_limit": output_limit,
        }
    )
