"""Explicit output validation profiles; never reinterpret already-bound operations."""

from insrc.domain.codec import require

OUTPUT_PROFILE = "compatible/v2"


def validate_output_profile(profile: str | None) -> None:
    require(profile is None or profile == OUTPUT_PROFILE, "Unknown knowledge output profile")
