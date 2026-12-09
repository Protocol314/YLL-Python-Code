"""Colab 노트북의 코드 셀을 로컬에서 순서대로 실행해 깨진 곳을 찾는다.

Colab 실행을 대체하지 않는다. Colab과 다른 점(의도적):
- Drive와 ``/content`` 대신 임시 폴더, pip 설치 생략(현재 venv).
- 기본 노트북의 저장소 준비 셀은 임시 경로에 GitHub 저장소를 복제한다.
- 가중치는 다운로드하지 않고 로컬 파일을 복사.
- ``IPython.display`` 대신 기록만, matplotlib Agg 백엔드.
- 입력 세션은 이미지 1장 + **합성** 촬영 시각(실측 아님).
- 파인튜닝 셀(RUN_TRAIN=False)은 돌지 않는다.

사용 (저장소 루트, vision extra가 설치된 .venv)::

    .venv\\Scripts\\python.exe tools/check_colab_notebook.py \\
        --weights weights/yolo26n.pt --image data/bench/bus.jpg --work <임시폴더>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import shutil
import time

NOTEBOOK = (
    pathlib.Path(__file__).resolve().parents[1]
    / "archive/notebooks/YLL_colab_yolo26n_lidar.ipynb"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=pathlib.Path, required=True)
    parser.add_argument("--image", type=pathlib.Path, required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--notebook", type=pathlib.Path, default=NOTEBOOK)
    args = parser.parse_args()
    weights, image = args.weights.resolve(), args.image.resolve()
    work = args.work.resolve() / time.strftime("run_%Y%m%dT%H%M%S")  # 새 폴더만 사용
    content = work / "content"
    drive_root = content / "drive" / "MyDrive" / "YLL"
    repo_dir = content / "YLL"
    session = drive_root / "sessions" / "S001"
    (session / "images").mkdir(parents=True)
    shutil.copy(image, session / "images" / "frame_000000.jpg")
    with open(session / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame_id", "image_path", "stamp_ns", "time_domain"])
        writer.writerow(["cam_000000", "images/frame_000000.jpg", 1_000_000_000, "SIM_TIME"])

    os.environ["MPLBACKEND"] = "Agg"
    shown: list[str] = []
    cells = [
        c
        for c in json.loads(args.notebook.read_text(encoding="utf-8"))["cells"]
        if c["cell_type"] == "code"
    ]
    g: dict = {
        "__name__": "__main__",
        "_record_display": lambda obj: shown.append(type(obj).__name__),
    }
    for i, cell in enumerate(cells):
        src = "".join(cell["source"])
        src = src.replace('"/content/drive/MyDrive/YLL"', repr(str(drive_root)))
        src = src.replace('"/content/YLL"', repr(str(repo_dir)))
        src = src.replace('run([sys.executable, "-m", "pip",', 'print(["SKIPPED: pip",')
        src = src.replace("from IPython.display import display", "display = _record_display")
        if "model = YOLO(BASE_WEIGHTS)" in src:
            shutil.copy(weights, repo_dir / "yolo26n.pt")
        if i == 0:
            src += "\nUSE_DRIVE = False\n"
        start = time.perf_counter()
        exec(compile(src, f"cell{i}", "exec"), g)
        print(f"----- code cell {i} ok ({time.perf_counter() - start:.1f} s)", flush=True)

    manifest = next((drive_root / "handoff").glob("*/handoff_manifest.json"))
    m = json.loads(manifest.read_text(encoding="utf-8"))
    print("all", len(cells), "code cells ok | frames:", len(g["frames"]), "| previews:", shown)
    print("outputs:", [pathlib.Path(o["path_on_drive"]).name for o in m["inference"]["outputs"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
