"""Explicit finite learning retries; transport remains one request per attempt."""

import math
from dataclasses import dataclass
from typing import ClassVar

from insrc.domain.codec import require
from insrc.learning.contracts import LearningContract

TRANSIENT_HTTP = frozenset({408, 409, 429, 500, 502, 503, 504})


@dataclass(frozen=True, kw_only=True)
class LearningRetryPolicy(LearningContract):
    schema_version: ClassVar[str] = "insrc.learning-retry/v1"
    max_attempts: int = 3
    max_format_retries: int = 1
    initial_delay_seconds: float = 0.25
    max_delay_seconds: float = 2.0

    def validate(self) -> None:
        require(
            type(self.max_attempts) is int and 1 <= self.max_attempts <= 3, "Learning retry limit"
        )
        require(
            type(self.max_format_retries) is int and 0 <= self.max_format_retries <= 1,
            "Learning format retry limit",
        )
        require(
            all(
                type(value) in (int, float) and math.isfinite(value)
                for value in (self.initial_delay_seconds, self.max_delay_seconds)
            )
            and 0 <= self.initial_delay_seconds <= self.max_delay_seconds <= 60,
            "Learning retry delay limit",
        )


def retry_delay(
    policy: LearningRetryPolicy,
    index: int,
    *,
    http_status: int | None = None,
    error_code: str | None = None,
    may_have_been_sent: bool = False,
    retry_after: float | None = None,
) -> float | None:
    """Next delay after this zero-based physical attempt; None means stop.

    A definite HTTP error response can be retried under the explicit policy.
    Connection failure is retryable only when transport proves it was not sent.
    Never shorten Retry-After to force another request into the bounded delay.
    """
    require(type(index) is int and index >= 0, "Learning retry attempt index")
    if index + 1 >= policy.max_attempts:
        return None
    if not (
        error_code == "http_error"
        and http_status in TRANSIENT_HTTP
        or error_code in {"timeout", "transport_error"}
        and not may_have_been_sent
    ):
        return None
    if retry_after is not None:
        if (
            type(retry_after) not in (int, float)
            or not math.isfinite(retry_after)
            or not 0 <= retry_after <= policy.max_delay_seconds
        ):
            return None
        return float(retry_after)
    return float(min(policy.max_delay_seconds, policy.initial_delay_seconds * 2**index))
