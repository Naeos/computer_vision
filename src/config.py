"""config.yaml 읽기와 기본 검증."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# 프로젝트 루트 (src/의 상위 폴더). 상대 경로는 모두 이 기준으로 해석한다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ConfigError(ValueError):
    """설정 파일 내용이 잘못되었을 때 발생."""


def resolve_path(path: str | Path) -> Path:
    """상대 경로를 프로젝트 루트 기준 절대 경로로 바꾼다."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """YAML 설정을 읽고 필수 항목을 검증해 dict로 돌려준다."""
    path = resolve_path(path)
    if not path.exists():
        raise ConfigError(f"설정 파일을 찾을 수 없습니다: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """모델 연동에 꼭 필요한 값이 비어 있거나 모순되면 바로 알려 준다."""
    for section in ("model", "preprocess", "inference", "video", "display"):
        if section not in cfg:
            raise ConfigError(f"config.yaml에 '{section}' 항목이 없습니다.")

    m = cfg["model"]
    for key in ("arch", "num_outputs", "class_names", "positive_class"):
        if m.get(key) in (None, "", []):
            raise ConfigError(f"config.yaml의 model.{key} 값이 비어 있습니다. 팀원에게 확인해 주세요.")
    if m["num_outputs"] not in (1, 2):
        raise ConfigError("model.num_outputs는 1(sigmoid) 또는 2(softmax)여야 합니다.")
    if len(m["class_names"]) != 2:
        raise ConfigError("model.class_names에는 클래스 이름 2개를 순서대로 적어야 합니다.")
    if m["positive_class"] not in m["class_names"]:
        raise ConfigError("model.positive_class가 model.class_names 안에 없습니다.")

    p = cfg["preprocess"]
    for key in ("resize", "mean", "std"):
        if p.get(key) in (None, "", []):
            raise ConfigError(f"config.yaml의 preprocess.{key} 값이 비어 있습니다. 팀원에게 확인해 주세요.")

    thr = cfg["inference"].get("confidence_threshold", 0.5)
    if not 0.0 <= float(thr) <= 1.0:
        raise ConfigError("inference.confidence_threshold는 0~1 사이여야 합니다.")
    if float(cfg["video"].get("sample_fps", 0)) <= 0:
        raise ConfigError("video.sample_fps는 0보다 커야 합니다.")
