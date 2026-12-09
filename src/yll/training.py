"""독립 라벨 기반의 재현 가능한 초소형 로지스틱 회귀 학습.

이 모듈은 점수만 만든다. 관측 상태, 거리, 경고 및 안전 정책을 변경하지 않는다.
점수는 보정된 확률이 아니며 합성 실험 결과는 실제 성능이 아니다.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
from dataclasses import dataclass
from typing import Any

from .types import FeatureVector


@dataclass(frozen=True)
class TrainingExample:
    session_id: str
    scene_id: str
    physical_object_id: str
    vector: FeatureVector


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    epochs: int
    learning_rate: float
    l2: float
    train_fraction: float
    validation_fraction: float

    def __post_init__(self) -> None:
        if self.epochs < 1 or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        if not math.isfinite(self.l2) or self.l2 < 0:
            raise ValueError("l2 must be non-negative")
        if not 0 < self.train_fraction < 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("split fractions must lie between 0 and 1")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("test fraction must be positive")


def _validate(examples: list[TrainingExample], feature_order: tuple[str, ...]) -> str:
    if not feature_order or len(set(feature_order)) != len(feature_order):
        raise ValueError("feature_order must contain distinct feature names")
    if len(examples) < 3:
        raise ValueError("at least three examples required")
    ids: set[str] = set()
    versions = set()
    for example in examples:
        v = example.vector
        if not all((example.session_id, example.scene_id, example.physical_object_id)):
            raise ValueError("session, scene and physical object identifiers are required")
        if v.sample_id in ids:
            raise ValueError("duplicate sample_id")
        ids.add(v.sample_id)
        versions.add(v.feature_order_version)
        if set(v.features) != set(feature_order) or set(v.masks) != set(feature_order):
            raise ValueError("feature keys and masks must match feature_order")
        if v.label is None or v.label.is_true_hazard is None:
            raise ValueError("independent is_true_hazard label is required")
        for name in feature_order:
            value = v.features[name]
            if value is not None and not math.isfinite(value):
                raise ValueError("features must be finite or null")
    if len(versions) != 1:
        raise ValueError("feature order versions differ")
    return next(iter(versions))


def split_examples(
    examples: list[TrainingExample], config: TrainingConfig
) -> dict[str, list[TrainingExample]]:
    """연결된 session/scene/object 묶음은 같은 분할에 둔다(전이적 누수 포함)."""
    parent = list(range(len(examples)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[str, str], int] = {}
    for i, ex in enumerate(examples):
        for field, value in (
            ("session", ex.session_id),
            ("scene", ex.scene_id),
            ("object", ex.physical_object_id),
        ):
            key = (field, value)
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    groups: dict[int, list[TrainingExample]] = {}
    for i, ex in enumerate(examples):
        groups.setdefault(root(i), []).append(ex)
    components = sorted(groups.values(), key=lambda g: min(e.vector.sample_id for e in g))
    if len(components) < 3:
        raise ValueError("at least three independent session/scene/object groups required")
    random.Random(config.seed).shuffle(components)
    n = len(components)
    n_train = max(1, min(n - 2, round(n * config.train_fraction)))
    n_val = max(1, min(n - n_train - 1, round(n * config.validation_fraction)))
    chunks = (
        components[:n_train],
        components[n_train : n_train + n_val],
        components[n_train + n_val :],
    )
    result = {
        name: [e for group in chunk for e in group]
        for name, chunk in zip(("train", "validation", "test"), chunks, strict=True)
    }
    assert_no_group_leakage(result)
    return result


def assert_no_group_leakage(splits: dict[str, list[TrainingExample]]) -> None:
    for attr in ("session_id", "scene_id", "physical_object_id"):
        groups = [
            {getattr(e, attr) for e in splits[name]} for name in ("train", "validation", "test")
        ]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError(f"{attr} overlaps between splits")


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    e = math.exp(value)
    return e / (1 + e)


def _features(
    vector: FeatureVector, order: tuple[str, ...], means: list[float], scales: list[float]
) -> list[float]:
    values = []
    masks = []
    for i, name in enumerate(order):
        value = vector.features[name]
        present = value is not None
        values.append(((value if present else means[i]) - means[i]) / scales[i])
        masks.append(float(present))
    return values + masks


def _score(weights: list[float], bias: float, x: list[float]) -> float:
    return _sigmoid(bias + sum(w * v for w, v in zip(weights, x, strict=True)))


def _metrics(
    rows: list[TrainingExample],
    order: tuple[str, ...],
    means: list[float],
    scales: list[float],
    weights: list[float],
    bias: float,
    threshold: float,
) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        actual = row.vector.label.is_true_hazard  # type: ignore[union-attr]
        predicted = _score(weights, bias, _features(row.vector, order, means, scales)) >= threshold
        if predicted and actual:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train_model(
    examples: list[TrainingExample],
    feature_order: tuple[str, ...],
    config: TrainingConfig,
    *,
    git_commit: str,
    git_dirty: bool,
    license_notes: str,
    preset_splits: dict[str, list[TrainingExample]] | None = None,
) -> dict[str, Any]:
    """train만으로 전처리·가중치를, validation만으로 임계값을 선택한다."""
    version = _validate(examples, feature_order)
    if not git_commit or not license_notes or not isinstance(git_dirty, bool):
        raise ValueError("git commit, dirty flag, and license notes are required")
    if preset_splits is None:
        splits = split_examples(examples, config)
    else:
        if set(preset_splits) != {"train", "validation", "test"}:
            raise ValueError("preset_splits must contain train, validation, and test")
        if any(not preset_splits[name] for name in ("train", "validation", "test")):
            raise ValueError("preset_splits must all contain at least one labeled sample")
        flattened = [e for name in ("train", "validation", "test") for e in preset_splits[name]]
        expected = {e.vector.sample_id: e for e in examples}
        actual = {e.vector.sample_id: e for e in flattened}
        if len(flattened) != len(expected) or actual != expected:
            raise ValueError("preset_splits must contain each supplied sample exactly once")
        assert_no_group_leakage(preset_splits)
        splits = preset_splits
    train, val = splits["train"], splits["validation"]
    for name, subset in (("train", train), ("validation", val)):
        if len({e.vector.label.is_true_hazard for e in subset}) != 2:  # type: ignore[union-attr]
            raise ValueError(f"{name} split requires both hazard labels")
    means, scales = [], []
    for name in feature_order:
        values = [e.vector.features[name] for e in train if e.vector.features[name] is not None]
        mean = sum(values) / len(values) if values else 0.0
        variance = sum((x - mean) ** 2 for x in values) / len(values) if values else 0.0
        means.append(mean)
        scales.append(math.sqrt(variance) if variance > 0 else 1.0)
    weights = [0.0] * (len(feature_order) * 2)
    bias = 0.0
    for _ in range(config.epochs):
        gradient = [0.0] * len(weights)
        bias_gradient = 0.0
        for row in train:
            x = _features(row.vector, feature_order, means, scales)
            y = float(row.vector.label.is_true_hazard)  # type: ignore[union-attr]
            error = _score(weights, bias, x) - y
            bias_gradient += error
            for i, value in enumerate(x):
                gradient[i] += error * value
        for i in range(len(weights)):
            weights[i] -= config.learning_rate * (gradient[i] / len(train) + config.l2 * weights[i])
        bias -= config.learning_rate * bias_gradient / len(train)
        if not math.isfinite(bias) or not all(math.isfinite(w) for w in weights):
            raise ValueError("non-finite model parameters; change training configuration")
    val_scores = [
        _score(weights, bias, _features(e.vector, feature_order, means, scales)) for e in val
    ]
    # validation의 F1 최대값, 동점이면 더 높은 임계값을 선택한다.
    candidates = sorted({0.5, *val_scores})
    threshold = max(
        candidates,
        key=lambda t: (_metrics(val, feature_order, means, scales, weights, bias, t)["f1"], t),
    )
    dataset_payload = [
        {
            "session_id": e.session_id,
            "scene_id": e.scene_id,
            "physical_object_id": e.physical_object_id,
            "vector": e.vector.to_dict(),
        }
        for e in sorted(examples, key=lambda item: item.vector.sample_id)
    ]
    digest = hashlib.sha256(
        json.dumps(dataset_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    artifact: dict[str, Any] = {
        "artifact_version": 1,
        "model_type": "logistic_regression_stdlib",
        "score_is_calibrated": False,
        "purpose": "research_only_no_safety_policy",
        "feature_order_version": version,
        "feature_order": list(feature_order),
        "preprocessing": {
            "missing": "train_mean_plus_presence_mask",
            "mean": means,
            "scale": scales,
            "encoded_order": list(feature_order) + [f"{name}__present" for name in feature_order],
        },
        "weights": weights,
        "bias": bias,
        "threshold": threshold,
        "threshold_selection": "validation_max_f1_tie_highest",
        "training_config": vars(config),
        "dataset_sha256": digest,
        "splits": {
            name: {
                "sample_ids": sorted(e.vector.sample_id for e in rows),
                "session_ids": sorted({e.session_id for e in rows}),
                "scene_ids": sorted({e.scene_id for e in rows}),
                "physical_object_ids": sorted({e.physical_object_id for e in rows}),
            }
            for name, rows in splits.items()
        },
        "metrics": {
            name: _metrics(rows, feature_order, means, scales, weights, bias, threshold)
            for name, rows in splits.items()
        },
        "environment": {
            "framework": "Python standard library",
            "python": platform.python_version(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "license_notes": license_notes,
    }
    payload = json.dumps(
        {"weights": weights, "bias": bias}, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    artifact["weights_sha256"] = hashlib.sha256(payload).hexdigest()
    return artifact


def score_model(artifact: dict[str, Any], vector: FeatureVector) -> float:
    """비보정 점수만 반환. 이 함수는 입력 상태나 경고를 바꾸지 않는다."""
    order = tuple(artifact["feature_order"])
    if vector.feature_order_version != artifact["feature_order_version"]:
        raise ValueError("feature version mismatch")
    if set(vector.features) != set(order) or set(vector.masks) != set(order):
        raise ValueError("feature keys or masks mismatch")
    if any(value is not None and not math.isfinite(value) for value in vector.features.values()):
        raise ValueError("features must be finite or null")
    p = artifact["preprocessing"]
    return _score(
        artifact["weights"], artifact["bias"], _features(vector, order, p["mean"], p["scale"])
    )
