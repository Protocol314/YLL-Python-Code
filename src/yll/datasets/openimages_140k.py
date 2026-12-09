"""Plan the YLL Open Images training subset without downloading image bytes."""

from __future__ import annotations

import csv
import hashlib
import math
import random
import re
from pathlib import Path

_CLASS_INDEX = {"obstacle": 0, "person": 1}
_IMAGE_ID = re.compile(r"[0-9a-f]{16}")
_BOX_COLUMNS = ("XMin", "XMax", "YMin", "YMax")


def _box(row: dict[str, str]) -> tuple[float, float, float, float] | None:
    try:
        coordinates = [float(row[name]) for name in _BOX_COLUMNS]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in coordinates):
        return None
    x1, x2, y1, y2 = [min(max(value, 0.0), 1.0) for value in coordinates]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    w, h = x2 - x1, y2 - y1
    if round(w, 6) == 0 or round(h, 6) == 0:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, w, h


def _targets(total_images: int) -> dict[str, int]:
    val = min(total_images - 1, max(1, (total_images * 15 + 50) // 100))
    background = (total_images * 5 + 50) // 100
    val_background = (background * val + total_images // 2) // total_images
    train_background = background - val_background
    return {
        "train_positive": total_images - val - train_background,
        "val_positive": val - val_background,
        "train_background": train_background,
        "val_background": val_background,
    }


def _round_robin(pools: list[list[str]], limit: int, rng: random.Random) -> list[str]:
    for pool in pools:
        rng.shuffle(pool)
    chosen: set[str] = set()
    ordered = []
    while pools and len(ordered) < limit:
        remaining = []
        for pool in pools:
            while pool and pool[-1] in chosen:
                pool.pop()
            if pool:
                image_id = pool.pop()
                ordered.append(image_id)
                chosen.add(image_id)
                if len(ordered) == limit:
                    return ordered
            if pool:
                remaining.append(pool)
        pools = remaining
    return ordered


def plan_images(
    annotation_csv: Path,
    classes_csv: Path,
    class_map: dict[str, str],
    *,
    total_images: int = 140_000,
    seed: int = 42,
) -> dict:
    """Return deterministic train/val foreground and background lists and quotas.

    The two CSV passes keep one integer mask per candidate in the first pass
    and materialize box strings only for selected and reserve images in the second.
    Annotation IDs without mapped boxes are background candidates.
    """
    if not isinstance(total_images, int) or total_images < 2:
        raise ValueError("total_images must be an integer of at least 2")
    if set(class_map.values()) != _CLASS_INDEX.keys():
        raise ValueError("class_map must map to exactly obstacle and person")
    sources = sorted(class_map)
    source_bits = {source: 2 << index for index, source in enumerate(sources)}
    with classes_csv.open(encoding="utf-8-sig", newline="") as file:
        label_names = {
            row["LabelName"]: row["DisplayName"]
            for row in csv.DictReader(file)
            if row["DisplayName"] in class_map
        }
    missing = set(class_map) - set(label_names.values())
    if missing:
        raise ValueError(f"Open Images has no classes named {sorted(missing)}")

    masks: dict[str, int] = {}
    label_bits = {label: source_bits[source] for label, source in label_names.items()}
    with annotation_csv.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        required = {"ImageID", "LabelName", "IsGroupOf", "IsDepiction", *_BOX_COLUMNS}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError("missing required Open Images box annotation columns")
        for row in rows:
            image_id = row["ImageID"]
            mask = masks.get(image_id)
            if mask is None:
                if not _IMAGE_ID.fullmatch(image_id):
                    raise ValueError(f"invalid Open Images image ID: {image_id!r}")
                masks[image_id] = mask = 0
            bit = label_bits.get(row["LabelName"])
            if bit is None or mask == -1:
                continue
            if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                masks[image_id] = -1
            else:
                # A mapped but unusable box must not make this image a background.
                masks[image_id] = mask | 1 | (bit if mask & bit or _box(row) else 0)

    positive = {split: [[] for _ in sources] for split in ("train", "val")}
    background: dict[str, list[str]] = {"train": [], "val": []}
    eligible = {"train_positive": 0, "val_positive": 0, "train_background": 0, "val_background": 0}
    for image_id in sorted(masks):
        mask = masks[image_id]
        if mask in (-1, 1):
            continue
        raw = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
        split = "val" if int.from_bytes(raw[:4], "big") / 2**32 < 0.15 else "train"
        if mask == 0:
            background[split].append(image_id)
            eligible[f"{split}_background"] += 1
            continue
        eligible[f"{split}_positive"] += 1
        bits = mask >> 1
        while bits:
            bit = bits & -bits
            positive[split][bit.bit_length() - 1].append(image_id)
            bits ^= bit
    excluded = sum(mask == -1 for mask in masks.values())
    invalid_only = sum(mask == 1 for mask in masks.values())
    del masks

    targets = _targets(total_images)
    for bucket, quota in targets.items():
        if eligible[bucket] < quota:
            raise ValueError(
                f"not enough Open Images candidates for {bucket}: {eligible[bucket]} < {quota}"
            )

    rng = random.Random(seed)
    selected: dict[str, list[str]] = {}
    for split in ("train", "val"):
        bucket = f"{split}_positive"
        target = targets[bucket]
        selected[bucket] = _round_robin(positive[split], target + (target + 19) // 20, rng)
        bucket = f"{split}_background"
        target = targets[bucket]
        rng.shuffle(background[split])
        selected[bucket] = background[split][: target + (target + 19) // 20]
    del positive, background

    positives = {
        image_id: []
        for split in ("train", "val")
        for image_id in selected[f"{split}_positive"]
    }
    classes = {label: _CLASS_INDEX[class_map[source]] for label, source in label_names.items()}
    with annotation_csv.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            lines = positives.get(row["ImageID"])
            cls = classes.get(row["LabelName"])
            if lines is None or cls is None:
                continue
            coords = _box(row)
            if coords is not None:
                lines.append(f"{cls} " + " ".join(f"{value:.6f}" for value in coords) + "\n")
    if any(not lines for lines in positives.values()):
        raise ValueError("selected positive image lost all of its annotations")

    return {
        "targets": targets,
        "buckets": {
            bucket: [
                [image_id, "".join(sorted(set(positives.get(image_id, ()))))]
                for image_id in image_ids
            ]
            for bucket, image_ids in selected.items()
        },
        "eligible": eligible,
        "excluded_marked_images": excluded,
        "excluded_invalid_only_images": invalid_only,
        "seed": seed,
        "total_images": total_images,
    }
