"""검증한 라이브 대응 후보에만 로컬 연구용 판단 점수를 붙인다."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from ..association import AssociationResult
from ..feature_extractor import extract_features
from ..training import score_model
from ..types import FusionCandidate, VisionDetectionFrame

FEATURES = (
    "vision_confidence", "bbox_cx", "bbox_cy", "bbox_width", "bbox_height",
    "projected_hit_count", "projected_nearest_range_m", "projected_median_range_m",
    "projected_range_spread_m", "pair_skew_ms",
)


class DecisionModel:
    def __init__(self, path: Path) -> None:
        with path.open("rb") as source:
            data = source.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("경량 판단 모델 JSON이 16 MiB를 초과합니다.")
        artifact = json.loads(data)
        if not isinstance(artifact, dict) or (
            type(artifact.get("artifact_version")) is not int
            or artifact["artifact_version"] != 1
            or artifact.get("model_type") != "logistic_regression_stdlib"
            or artifact.get("feature_order_version") != "synthetic-candidate-v1"
            or artifact.get("score_is_calibrated") is not False
            or artifact.get("purpose") != "research_only_no_safety_policy"
        ):
            raise ValueError("현행 연구용 경량 판단 모델 산출물이 필요합니다.")
        names = artifact.get("feature_order")
        if not isinstance(names, list) or not 12 <= len(names) <= 128 or any(
            not isinstance(name, str) or len(name) > 128 for name in names
        ):
            raise ValueError("경량 판단 모델 특징 순서를 확인하세요.")
        class_features = names[:-len(FEATURES)]
        if (
            names[-len(FEATURES):] != list(FEATURES) or class_features[-1] != "class:other"
            or len(set(names)) != len(names)
            or not all(name.startswith("class:") and name[6:] for name in class_features)
        ):
            raise ValueError("경량 판단 모델 특징이 현재 라이브 추출기와 일치하지 않습니다.")
        pre = artifact.get("preprocessing")
        if (not isinstance(pre, dict) or pre.get("missing") != "train_mean_plus_presence_mask"
                or pre.get("encoded_order") != names + [f"{name}__present" for name in names]):
            raise ValueError("경량 판단 모델 전처리를 확인하세요.")
        for values, count in (
            (artifact.get("weights"), len(names) * 2),
            (pre.get("mean"), len(names)),
            (pre.get("scale"), len(names)),
            ([artifact.get("bias"), artifact.get("threshold")], 2),
        ):
            if not isinstance(values, list) or len(values) != count or any(
                type(value) not in (int, float) or not -1e100 <= value <= 1e100 for value in values
            ):
                raise ValueError("경량 판단 모델 계수와 전처리 값은 유한해야 합니다.")
        if any(scale <= 0 for scale in pre["scale"]) or not 0 <= artifact["threshold"] <= 1:
            raise ValueError("경량 판단 모델 스케일 또는 임계값 범위를 확인하세요.")
        encoded_weights = json.dumps(
            {"weights": artifact["weights"], "bias": artifact["bias"]},
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()
        if artifact.get("weights_sha256") != hashlib.sha256(encoded_weights).hexdigest():
            raise ValueError("경량 판단 모델 계수의 SHA-256이 일치하지 않습니다.")
        self.model_id = hashlib.sha256(data).hexdigest()
        self._artifact = artifact
        self._vocabulary = tuple(name[6:] for name in class_features[:-1])

    def score(
        self, frame: VisionDetectionFrame, candidate: FusionCandidate, match: AssociationResult,
    ) -> dict[str, Any]:
        features = extract_features(frame, candidate, match, class_vocabulary=self._vocabulary)
        score = score_model(self._artifact, features)
        if not math.isfinite(score):
            raise ValueError("경량 판단 모델 점수가 유한하지 않습니다.")
        threshold = self._artifact["threshold"]
        return {
            "decision_score": score, "decision_threshold": threshold,
            "decision_above_threshold": score >= threshold,
        }
