"""계약 레코드의 JSON Schema 파일 생성·검사.

사용법::

    python -m yll.schema --out schemas          # 생성(덮어씀)
    python -m yll.schema --out schemas --check  # 커밋된 파일과 다르면 종료 코드 1

``schemas/``는 다른 에이전트(Codex 등)와 공유하는 언어 중립 계약이다. 직접 편집하지 말고
``types.py``를 고친 뒤 다시 생성한다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ._record import json_schema
from .types import CONTRACT_RECORDS


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def render_schemas() -> dict[str, str]:
    """파일명 → JSON 텍스트."""
    return {
        f"{_snake(cls.__name__)}.schema.json": json.dumps(
            json_schema(cls), ensure_ascii=False, indent=2
        )
        + "\n"
        for cls in CONTRACT_RECORDS
    }


def stale_files(out_dir: Path) -> list[str]:
    """생성 결과와 다른(또는 없는) 파일 이름 목록."""
    stale = []
    for name, text in render_schemas().items():
        path = out_dir / name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(name)
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("schemas"))
    parser.add_argument("--check", action="store_true", help="파일을 쓰지 않고 불일치만 검사")
    args = parser.parse_args(argv)
    if args.check:
        stale = stale_files(args.out)
        for name in stale:
            print(f"out of date: {args.out / name}")
        return 1 if stale else 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in render_schemas().items():
        with open(args.out / name, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
