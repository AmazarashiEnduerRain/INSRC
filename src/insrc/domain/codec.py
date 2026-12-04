"""Strict, versioned JSON for explicitly requested contract types."""

import json
import math
import types
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, TypeVar, Union, cast, get_args, get_origin, get_type_hints
from uuid import UUID

SCHEMA_VERSION = "insrc.runtime/v1"
MAX_JSON_BYTES = 1024 * 1024  # 当前实现的解析上限


class ContractError(ValueError):
    """Invalid structure or transition; messages never echo external payloads."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


@dataclass(frozen=True, kw_only=True)
class Contract:
    schema_version: ClassVar[str] = SCHEMA_VERSION

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for field in fields(self):
            _check(getattr(self, field.name), hints[field.name])
        self.validate()

    def validate(self) -> None:
        pass


T = TypeVar("T", bound=Contract)


def _check(value: object, annotation: Any) -> None:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        for member in args:
            try:
                _check(value, member)
                return
            except ContractError:
                continue
        raise ContractError("Invalid union value")
    if origin is tuple:
        require(type(value) is tuple, "Expected immutable tuple")
        for item in cast(tuple[object, ...], value):
            _check(item, args[0])
    elif annotation is float:
        require(type(value) in (int, float), "Expected finite numeric value")
        try:
            require(math.isfinite(cast(float, value)), "Non-finite number")
        except OverflowError:
            raise ContractError("Numeric value out of range") from None
    elif annotation in (str, int, bool, type(None)):
        require(type(value) is annotation, "Incorrect scalar type")
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                raise ContractError("Invalid Unicode text") from None
    else:
        require(isinstance(value, annotation), "Incorrect contract field type")
        if isinstance(value, UUID):
            require(value.int != 0, "Nil identifier")


def _encode(value: object) -> Any:
    if isinstance(value, Contract):
        return {
            "type": type(value).__name__,
            "schema_version": value.schema_version,
            **{field.name: _encode(getattr(value, field.name)) for field in fields(value)},
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


def _decode(value: Any, annotation: Any) -> Any:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        for member in args:
            try:
                return _decode(value, member)
            except (ContractError, ValueError, TypeError):
                continue
        raise ContractError("Invalid tagged union")
    if origin is tuple:
        require(type(value) is list, "Expected JSON array")
        return tuple(_decode(item, args[0]) for item in value)
    if isinstance(annotation, type) and issubclass(annotation, Contract):
        require(type(value) is dict, "Expected contract object")
        names = {field.name for field in fields(annotation)}
        require(set(value) == names | {"type", "schema_version"}, "Missing or unknown fields")
        require(value["type"] == annotation.__name__, "Incorrect contract tag")
        require(value["schema_version"] == annotation.schema_version, "Unsupported schema version")
        hints = get_type_hints(annotation)
        return annotation(**{name: _decode(value[name], hints[name]) for name in names})
    if annotation in (UUID, datetime) or (
        isinstance(annotation, type) and issubclass(annotation, Enum)
    ):
        require(type(value) is str, "Expected encoded identifier, timestamp or enum")
        try:
            return datetime.fromisoformat(value) if annotation is datetime else annotation(value)
        except ValueError:
            raise ContractError("Invalid identifier, timestamp or enum") from None
    _check(value, annotation)
    return value


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def strict_json(text: str, max_bytes: int = MAX_JSON_BYTES) -> Any:
    require(type(text) is str, "Expected JSON text")
    require(type(max_bytes) is int and max_bytes > 0, "Invalid JSON limit")
    try:
        require(len(text.encode("utf-8")) <= max_bytes, "JSON exceeds parsing limit")
        document = json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_constant=lambda _: (_ for _ in ()).throw(ContractError("Non-finite JSON")),
        )
        # The parser may produce infinity from exponents or surrogate strings from escapes.
        pending = [document]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                pending.extend(value)
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
            elif isinstance(value, (str, float)):
                _check(value, type(value))
        return document
    except (ValueError, RecursionError, UnicodeError):
        raise ContractError("Invalid JSON document") from None


def to_data(value: Contract) -> dict[str, Any]:
    return cast(dict[str, Any], _encode(value))


def compact_json(value: object) -> str:
    """Serialize plain JSON values with the established compact wire encoding.

    This does not convert Contract instances or normalize exceptions. Those
    decisions belong to the calling boundary. The spaced to_json recipe below
    remains separate because persisted contract fingerprints depend on it.
    """
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def json_bytes(value: object) -> bytes:
    return compact_json(value).encode("utf-8")


def to_json(value: Contract) -> str:
    return json.dumps(to_data(value), ensure_ascii=False, sort_keys=True, allow_nan=False)


def from_data(value: object, expected: type[T]) -> T:
    try:
        return cast(T, _decode(value, expected))
    except (ValueError, TypeError, RecursionError):
        raise ContractError("Invalid contract document") from None


def from_json(text: str, expected: type[T]) -> T:
    return from_data(strict_json(text), expected)
