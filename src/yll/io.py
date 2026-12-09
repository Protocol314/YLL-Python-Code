"""JSON / JSONL 직렬화.

- NaN·±Infinity는 읽기와 쓰기 모두에서 거부한다. ``null``과 유효성 플래그로 정규화한다.
- 결과 파일은 기본적으로 덮어쓰지 않는다 (스키마 변경 시 이전 결과 보존).
- 개행은 OS와 무관하게 ``\\n``으로 고정해 같은 입력이면 같은 바이트(같은 해시)가 나온다.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

from ._record import Record
from .exceptions import SchemaValidationError

R = TypeVar("R", bound=Record)


def _reject_constant(token: str) -> Any:
    raise SchemaValidationError(f"non-finite JSON constant {token!r} is not allowed; use null")


def dumps(obj: Record | dict[str, Any]) -> str:
    """한 줄 JSON. NaN/Inf가 있으면 ``ValueError``."""
    payload = obj.to_dict() if isinstance(obj, Record) else obj
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant)


def canonical_json(obj: Any) -> str:
    """해시 계산용 정규 JSON (키 정렬, 공백 없음)."""
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_for_write(path: Path, overwrite: bool):
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it explicitly")
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "w", encoding="utf-8", newline="\n")


def write_json(path: str | Path, record: Record, *, overwrite: bool = False) -> None:
    text = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False, indent=2)
    with _open_for_write(Path(path), overwrite) as fh:
        fh.write(text + "\n")


def read_json(path: str | Path, record_type: type[R]) -> R:
    with open(path, encoding="utf-8") as fh:
        data = loads(fh.read())
    return record_type.from_dict(data, path=str(path))


def write_jsonl(
    path: str | Path, records: Iterable[Record | dict[str, Any]], *, overwrite: bool = False
) -> int:
    """레코드(또는 JSON dict)를 한 줄씩 기록하고 줄 수를 반환한다."""
    count = 0
    with _open_for_write(Path(path), overwrite) as fh:
        for record in records:
            fh.write(dumps(record) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path, record_type: type[R]) -> list[R]:
    """한 파일 = 한 레코드 타입. 오류 메시지에 줄 번호를 포함한다."""
    out: list[R] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            loc = f"{path}:{lineno}"
            try:
                data = loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(f"{loc}: invalid JSON ({exc.msg})") from exc
            out.append(record_type.from_dict(data, path=loc))
    return out
