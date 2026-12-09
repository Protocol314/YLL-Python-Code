"""의존성 없는 엄격한 dataclass 레코드 기반.

모든 계약 레코드는 ``@dataclass(frozen=True, kw_only=True)``이며 :class:`Record`를 상속한다.
계약은 archive/docs/09_DATA_AND_INTERFACE_CONTRACTS.md를 참고한다. 생성 시 다음을 순서대로 검사한다.

1. 어노테이션 기준 런타임 타입 검사 (bool은 int가 아니고, 문자열 숫자는 숫자가 아니다).
2. ``spec(...)``로 선언한 제약(JSON Schema 키워드 이름 그대로).
3. 하위 클래스 ``_validate()``의 필드 간 불변식.

같은 어노테이션·제약으로 ``to_dict``/``from_dict``/``json_schema``를 만들기 때문에
Python 계약과 언어 중립 JSON Schema(``schemas/``)가 서로 어긋나지 않는다.

JSON 규칙: 기본값이 ``None``인 필드만 생략할 수 있다. 그 외 필드는 값이 ``null``이라도
반드시 키가 있어야 한다. 알 수 없는 키는 거부한다(오타·미래 스키마의 조용한 손실 방지).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
import typing
from enum import Enum
from typing import Any, ClassVar, TypeVar

from .exceptions import ContractViolationError, SchemaValidationError

R = TypeVar("R", bound="Record")

_NONE_TYPE = type(None)
_CONSTRAINT_KEYS = frozenset(
    {
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "minItems",
        "uniqueItems",
    }
)


def spec(default: Any = dataclasses.MISSING, **constraints: Any) -> Any:
    """제약이 붙은 dataclass 필드. 제약 키는 JSON Schema 키워드 이름을 쓴다."""
    unknown = set(constraints) - _CONSTRAINT_KEYS
    if unknown:
        raise TypeError(f"unknown constraint(s): {sorted(unknown)}")
    if default is dataclasses.MISSING:
        return dataclasses.field(metadata=constraints)
    return dataclasses.field(default=default, metadata=constraints)


@functools.cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _is_union(hint: Any) -> bool:
    return typing.get_origin(hint) in (typing.Union, types.UnionType)


def _optional_inner(hint: Any) -> Any | None:
    """``X | None``이면 X, 아니면 None."""
    if not _is_union(hint):
        return None
    args = typing.get_args(hint)
    non_none = [a for a in args if a is not _NONE_TYPE]
    if len(non_none) != 1 or len(non_none) == len(args):
        raise TypeError(f"only 'X | None' unions are supported, got {hint!r}")
    return non_none[0]


def _type_name(hint: Any) -> str:
    return getattr(hint, "__name__", repr(hint))


def _coerce(value: Any, hint: Any, path: str) -> Any:
    """런타임 타입을 검사하고 정규화한 값을 반환한다 (float 필드의 int → float)."""
    inner = _optional_inner(hint)
    if inner is not None:
        return None if value is None else _coerce(value, inner, path)

    origin = typing.get_origin(hint)
    if origin is tuple:
        if not isinstance(value, tuple):
            raise SchemaValidationError(f"{path}: expected tuple, got {type(value).__name__}")
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise SchemaValidationError(f"{path}: expected {len(args)} items, got {len(value)}")
        pairs = enumerate(zip(value, args, strict=True))
        return tuple(_coerce(v, a, f"{path}[{i}]") for i, (v, a) in pairs)
    if origin is dict:
        key_type, value_type = typing.get_args(hint)
        if not isinstance(value, dict):
            raise SchemaValidationError(f"{path}: expected mapping, got {type(value).__name__}")
        return {
            _coerce(k, key_type, f"{path}<key>"): _coerce(v, value_type, f"{path}[{k!r}]")
            for k, v in value.items()
        }

    if hint is bool:
        if not isinstance(value, bool):
            raise SchemaValidationError(f"{path}: expected bool, got {type(value).__name__}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaValidationError(f"{path}: expected int, got {type(value).__name__}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaValidationError(f"{path}: expected number, got {type(value).__name__}")
        if not math.isfinite(value):
            raise SchemaValidationError(
                f"{path}: non-finite number {value!r}; use null plus a validity flag"
            )
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise SchemaValidationError(f"{path}: expected str, got {type(value).__name__}")
        return value
    if isinstance(hint, type) and issubclass(hint, (Enum, Record)):
        if not isinstance(value, hint):
            raise SchemaValidationError(
                f"{path}: expected {hint.__name__}, got {type(value).__name__}"
            )
        return value
    raise TypeError(f"unsupported annotation {hint!r} at {path}")


def _check_constraints(value: Any, constraints: typing.Mapping[str, Any], path: str) -> None:
    if value is None or not constraints:
        return
    for key, limit in constraints.items():
        ok = True
        if key == "const":
            ok = value == limit
        elif key == "minimum":
            ok = value >= limit
        elif key == "maximum":
            ok = value <= limit
        elif key == "exclusiveMinimum":
            ok = value > limit
        elif key == "exclusiveMaximum":
            ok = value < limit
        elif key == "minLength":
            ok = len(value) >= limit
        elif key == "minItems":
            ok = len(value) >= limit
        elif key == "uniqueItems":
            ok = (not limit) or len(set(value)) == len(value)
        if not ok:
            raise SchemaValidationError(f"{path}: violates {key}={limit!r} (value={value!r})")


def _from_json(value: Any, hint: Any, path: str) -> Any:
    """JSON 값의 구조만 변환한다 (list → tuple, str → Enum, dict → Record).

    타입 검사는 생성자(``__post_init__``)가 맡는다.
    """
    if value is None:
        return None
    inner = _optional_inner(hint)
    if inner is not None:
        return _from_json(value, inner, path)

    origin = typing.get_origin(hint)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise SchemaValidationError(f"{path}: expected array, got {type(value).__name__}")
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_from_json(v, args[0], f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise SchemaValidationError(f"{path}: expected {len(args)} items, got {len(value)}")
        pairs = enumerate(zip(value, args, strict=True))
        return tuple(_from_json(v, a, f"{path}[{i}]") for i, (v, a) in pairs)
    if origin is dict:
        _, value_type = typing.get_args(hint)
        if not isinstance(value, dict):
            raise SchemaValidationError(f"{path}: expected object, got {type(value).__name__}")
        return {k: _from_json(v, value_type, f"{path}[{k!r}]") for k, v in value.items()}
    if isinstance(hint, type) and issubclass(hint, Enum):
        if not isinstance(value, str):
            raise SchemaValidationError(f"{path}: expected string enum, got {type(value).__name__}")
        try:
            return hint(value)
        except ValueError:
            allowed = [m.value for m in hint]
            raise SchemaValidationError(f"{path}: {value!r} is not one of {allowed}") from None
    if isinstance(hint, type) and issubclass(hint, Record):
        return hint.from_dict(value, path=path)
    return value


def _to_json(value: Any) -> Any:
    if isinstance(value, Record):
        return value.to_dict()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_to_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_json(v) for k, v in value.items()}
    return value


def _json_required(f: dataclasses.Field[Any]) -> bool:
    return f.default is not None


class Record:
    """계약 레코드 기반 클래스. 하위 클래스는 ``@dataclass(frozen=True, kw_only=True)``."""

    #: JSON Schema에만 추가로 실을 필드 간 규칙(``allOf``). Python 검증은 ``_validate``가 맡는다.
    _json_schema_rules: ClassVar[tuple[dict[str, Any], ...]] = ()

    def __post_init__(self) -> None:
        hints = _hints(type(self))
        name = type(self).__name__
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            path = f"{name}.{f.name}"
            value = _coerce(getattr(self, f.name), hints[f.name], path)
            _check_constraints(value, f.metadata, path)
            object.__setattr__(self, f.name, value)
        self._validate()

    def _validate(self) -> None:
        """필드 간 불변식. 하위 클래스에서 재정의한다."""

    def _fail(self, message: str) -> typing.NoReturn:
        raise ContractViolationError(f"{type(self).__name__}: {message}")

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: _to_json(getattr(self, f.name))
            for f in dataclasses.fields(self)  # type: ignore[arg-type]
        }

    @classmethod
    def from_dict(cls: type[R], data: Any, *, path: str = "") -> R:
        loc = path or cls.__name__
        if not isinstance(data, dict):
            raise SchemaValidationError(f"{loc}: expected object, got {type(data).__name__}")
        fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
        unknown = sorted(set(data) - set(fields))
        if unknown:
            raise SchemaValidationError(f"{loc}: unknown field(s) {unknown}")
        hints = _hints(cls)
        kwargs: dict[str, Any] = {}
        for name, f in fields.items():
            if name not in data:
                if _json_required(f):
                    raise SchemaValidationError(f"{loc}.{name}: required field missing")
                continue
            kwargs[name] = _from_json(data[name], hints[name], f"{loc}.{name}")
        try:
            return cls(**kwargs)
        except SchemaValidationError as exc:
            if not path:
                raise
            raise type(exc)(f"{path}: {exc}") from exc


# --------------------------------------------------------------------------- JSON Schema


def _type_schema(hint: Any, defs: dict[str, Any], constraints: typing.Mapping[str, Any]) -> dict:
    inner = _optional_inner(hint)
    if inner is not None:
        return {"anyOf": [_type_schema(inner, defs, constraints), {"type": "null"}]}

    origin = typing.get_origin(hint)
    schema: dict[str, Any]
    if origin is tuple:
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            schema = {"type": "array", "items": _type_schema(args[0], defs, {})}
        else:
            schema = {
                "type": "array",
                "prefixItems": [_type_schema(a, defs, {}) for a in args],
                "items": False,
                "minItems": len(args),
                "maxItems": len(args),
            }
    elif origin is dict:
        _, value_type = typing.get_args(hint)
        schema = {"type": "object", "additionalProperties": _type_schema(value_type, defs, {})}
    elif hint is bool:
        schema = {"type": "boolean"}
    elif hint is int:
        schema = {"type": "integer"}
    elif hint is float:
        schema = {"type": "number"}
    elif hint is str:
        schema = {"type": "string"}
    elif isinstance(hint, type) and issubclass(hint, Enum):
        schema = {"type": "string", "enum": [m.value for m in hint]}
    elif isinstance(hint, type) and issubclass(hint, Record):
        if hint.__name__ not in defs:
            defs[hint.__name__] = {}  # 재귀 방지용 자리표시
            defs[hint.__name__] = _object_schema(hint, defs)
        return {"$ref": f"#/$defs/{hint.__name__}"}
    else:
        raise TypeError(f"unsupported annotation {hint!r}")
    schema.update(constraints)
    return schema


def _object_schema(cls: type[Record], defs: dict[str, Any]) -> dict[str, Any]:
    hints = _hints(cls)
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    out: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {f.name: _type_schema(hints[f.name], defs, f.metadata) for f in fields},
        "required": [f.name for f in fields if _json_required(f)],
    }
    rules = cls.__dict__.get("_json_schema_rules", ())
    if rules:
        out["allOf"] = list(rules)
    return out


def json_schema(cls: type[Record]) -> dict[str, Any]:
    """레코드 클래스의 JSON Schema(Draft 2020-12)를 만든다."""
    defs: dict[str, Any] = {}
    body = _object_schema(cls, defs)
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": cls.__name__,
        **body,
    }
    if defs:
        schema["$defs"] = defs
    return schema
