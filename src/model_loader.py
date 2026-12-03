"""체크포인트 → nn.Module 생성/로드.

- 가중치 파일이 없으면 "더미 모드": ImageNet 사전학습 resnet18 + 출력 2개 fc (결과는 무의미).
- state_dict 키가 모델과 안 맞으면 빠진 키/남는 키를 알려 주고 멈춘다.
  (strict=False로 조용히 넘어가면 분류기가 무작위로 남아 결과가 엉망이 된다.)
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models

from .config import resolve_path

log = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """가중치를 모델에 올리지 못했을 때 발생 (메시지는 한국어)."""


@dataclass
class LoadedModel:
    """로드된 모델과 화면에 보여 줄 정보."""

    model: nn.Module
    device: torch.device
    arch: str
    num_params: int
    weights_path: str | None
    is_dummy: bool
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ 디바이스

def select_device(name: str = "auto") -> torch.device:
    """auto | cpu | cuda → torch.device. cuda를 요청했는데 없으면 cpu로 내려간다."""
    name = (name or "auto").lower()
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        log.warning("CUDA를 사용할 수 없어 CPU로 실행합니다.")
    return torch.device("cpu")


# ------------------------------------------------------------------ 모델 구조

def build_model(arch: str, num_outputs: int, pretrained: bool = False) -> nn.Module:
    """torchvision 모델을 만들고 마지막 분류층을 num_outputs 크기로 바꾼다.

    resnet 계열 → model.fc, vgg 등 classifier가 Sequential인 계열 → classifier의 마지막 Linear.
    """
    try:
        weights = "DEFAULT" if pretrained else None
        model = models.get_model(arch, weights=weights)
    except ValueError as e:
        raise ModelLoadError(f"torchvision에 '{arch}' 구조가 없습니다. config.yaml의 model.arch를 확인해 주세요.") from e
    _replace_head(model, num_outputs)
    return model


def _replace_head(model: nn.Module, num_outputs: int) -> None:
    """마지막 Linear 층을 출력 num_outputs개짜리로 교체한다."""
    if isinstance(getattr(model, "fc", None), nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
        return
    head = getattr(model, "classifier", None)
    if isinstance(head, nn.Linear):
        model.classifier = nn.Linear(head.in_features, num_outputs)
        return
    if isinstance(head, nn.Sequential):
        for idx in range(len(head) - 1, -1, -1):
            if isinstance(head[idx], nn.Linear):
                head[idx] = nn.Linear(head[idx].in_features, num_outputs)
                return
    raise ModelLoadError("이 구조의 마지막 분류층(fc / classifier)을 찾지 못했습니다. 로더 수정이 필요합니다.")


def count_params(model: nn.Module) -> int:
    """전체 파라미터 수."""
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ 체크포인트

def read_checkpoint(path: Path, trust_full_model: bool = False) -> dict[str, torch.Tensor] | nn.Module:
    """체크포인트를 읽는다. state_dict(권장)이면 dict, 전체 모델이면 nn.Module을 돌려준다.

    PyTorch 2.6+는 weights_only=True가 기본이라 전체 모델 파일은 실패한다.
    그 경우 config의 trust_full_model이 true일 때만 weights_only=False로 다시 연다.
    """
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        reason = f"(원인: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''})"
        # torch.save 결과는 항상 zip 파일이다. zip이 아니면 손상/다운로드 실패로 본다.
        # (손상 파일도 "Weights only load failed"라고 나와서 메시지만으로는 구분이 안 된다)
        if not zipfile.is_zipfile(path) or "Weights only load failed" not in str(e):
            raise ModelLoadError(f"가중치 파일을 읽을 수 없습니다. 다운로드가 덜 됐거나 손상된 파일일 수 있습니다.\n{reason}") from e
        if not trust_full_model:
            raise ModelLoadError(
                "가중치 파일을 안전 모드(weights_only=True)로 열 수 없습니다. 전체 모델(torch.save(model))로 "
                "저장된 파일로 보입니다.\n→ 팀원에게 torch.save(model.state_dict(), ...)로 다시 저장해 달라고 "
                "하거나, 믿을 수 있는 파일이면 config.yaml의 model.trust_full_model을 true로 바꿔 주세요.\n" + reason
            ) from e
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e2:  # 팀원 스크립트의 클래스 정의가 없거나 파일이 손상된 경우
            raise ModelLoadError(
                "전체 모델 파일을 불러오지 못했습니다. 학습 코드의 클래스 정의가 필요하거나 파일이 손상되었습니다.\n"
                "→ 팀원에게 state_dict로 다시 저장해 달라고 해 주세요.\n"
                f"(원인: {type(e2).__name__}: {str(e2).splitlines()[0][:200] if str(e2) else ''})"
            ) from e2

    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, dict):
        # {"state_dict": ...} / {"model_state_dict": ...} 처럼 한 번 감싼 경우
        for key in ("state_dict", "model_state_dict", "model"):
            inner = obj.get(key)
            if isinstance(inner, dict) and inner and all(isinstance(v, torch.Tensor) for v in inner.values()):
                return inner
            if isinstance(inner, nn.Module):
                return inner
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ModelLoadError(f"체크포인트 형식을 알 수 없습니다 (type={type(obj).__name__}). state_dict로 저장해 주세요.")


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """DataParallel로 학습해 키 앞에 붙은 'module.'을 뗀다."""
    if state_dict and all(k.startswith("module.") for k in state_dict):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def load_state_dict_strict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """키/모양이 하나라도 안 맞으면 무엇이 다른지 정리해서 ModelLoadError를 낸다."""
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    shape_diff = [
        f"{k}: 모델 {tuple(expected[k].shape)} ↔ 파일 {tuple(state_dict[k].shape)}"
        for k in expected
        if k in state_dict and expected[k].shape != state_dict[k].shape
    ]
    if missing or unexpected or shape_diff:
        lines = ["가중치 파일과 모델 구조가 맞지 않습니다. config.yaml의 model.arch / num_outputs를 확인하세요."]
        if missing:
            lines.append(f"- 모델에는 있는데 파일에 없는 키 {len(missing)}개: {_preview(missing)}")
        if unexpected:
            lines.append(f"- 파일에만 있는 키 {len(unexpected)}개: {_preview(unexpected)}")
        if shape_diff:
            lines.append(f"- 모양이 다른 키 {len(shape_diff)}개: {_preview(shape_diff)}")
        if any(".1.weight" in k for k in unexpected):
            lines.append("  (힌트: 팀원이 fc/classifier를 nn.Sequential(Dropout, Linear)로 바꾼 것 같습니다.)")
        raise ModelLoadError("\n".join(lines))
    model.load_state_dict(state_dict, strict=True)


def _preview(items: list[str], n: int = 6) -> str:
    """긴 키 목록은 앞 n개만 보여 준다."""
    shown = ", ".join(items[:n])
    return shown + (f" … 외 {len(items) - n}개" if len(items) > n else "")


# ------------------------------------------------------------------ 진입점

def load_model(cfg: dict[str, Any]) -> LoadedModel:
    """config 전체를 받아 모델을 만든다.

    - 가중치 파일 없음 → 더미 모드 (경고 표시)
    - 가중치 파일 있음 → strict 로드. 실패하면 ModelLoadError
    """
    m = cfg["model"]
    device = select_device(cfg["inference"].get("device", "auto"))
    weights = m.get("weights")
    path = resolve_path(weights) if weights else None

    if path is None or not path.exists():
        return load_dummy(device, int(m["num_outputs"]), reason=f"가중치 파일이 없습니다 ({path})")

    ckpt = read_checkpoint(path, trust_full_model=bool(m.get("trust_full_model", False)))
    if isinstance(ckpt, nn.Module):
        model = ckpt
        warnings = ["전체 모델 파일을 그대로 불러왔습니다 (trust_full_model=true)."]
    else:
        model = build_model(m["arch"], int(m["num_outputs"]), pretrained=False)
        load_state_dict_strict(model, strip_module_prefix(ckpt))
        warnings = []

    model.to(device).eval()
    check_output_size(model, device, int(m["num_outputs"]), model_input_size(cfg["preprocess"]))
    arch = m["arch"] if not isinstance(ckpt, nn.Module) else f"{type(model).__name__} (전체 모델)"
    return LoadedModel(model, device, arch, count_params(model), str(path), False, warnings)


def model_input_size(pre_cfg: dict[str, Any]) -> tuple[int, int]:
    """전처리를 거친 뒤 모델에 들어가는 (높이, 너비). center_crop → 고정 resize → 정수 resize 순."""
    crop = pre_cfg.get("center_crop")
    if crop:
        return (int(crop[0]), int(crop[1])) if isinstance(crop, (list, tuple)) else (int(crop), int(crop))
    resize = pre_cfg.get("resize")
    if isinstance(resize, (list, tuple)):
        return int(resize[0]), int(resize[1])
    return int(resize or 224), int(resize or 224)  # 짧은 변 기준 resize: 정사각형 입력이면 이 크기


def check_output_size(model: nn.Module, device: torch.device, num_outputs: int,
                      size: tuple[int, int] = (224, 224)) -> None:
    """시험 추론 1번으로 출력 개수가 config의 num_outputs와 같은지 확인한다.

    전체 모델 파일은 구조를 config로 만들지 않으므로, 여기서 확인하지 않으면
    출력 2개 모델을 sigmoid(1개)로 해석하는 식의 조용한 오류가 생긴다.
    """
    try:
        with torch.inference_mode():
            out = model(torch.zeros(1, 3, *size, device=device))
    except Exception as e:
        raise ModelLoadError(f"모델 시험 추론에 실패했습니다: {type(e).__name__}: {e}") from e
    got = out.reshape(1, -1).shape[1]
    if got != num_outputs:
        raise ModelLoadError(
            f"모델 출력 개수({got})가 config.yaml의 model.num_outputs({num_outputs})와 다릅니다. "
            "2 = softmax, 1 = sigmoid 중 팀원 모델에 맞게 고쳐 주세요."
        )


def load_dummy(device: torch.device, num_outputs: int = 2, reason: str = "") -> LoadedModel:
    """가중치가 오기 전 UI 개발용 더미 모델. ImageNet resnet18 + 무작위 분류층.

    출력 개수는 config의 num_outputs를 따라야 예측기(softmax/sigmoid)와 맞는다.
    """
    warnings = [f"{reason} → 더미 모델로 실행 중입니다. 결과는 의미가 없습니다."]
    try:
        model = build_model("resnet18", num_outputs, pretrained=True)
    except Exception as e:  # 오프라인이면 사전학습 가중치 다운로드가 실패할 수 있다
        log.warning("ImageNet 가중치 다운로드 실패, 무작위 초기화로 대체: %s", e)
        model = build_model("resnet18", num_outputs, pretrained=False)
        warnings.append("ImageNet 가중치도 받지 못해 완전 무작위 모델입니다.")
    model.to(device).eval()
    return LoadedModel(model, device, "resnet18 (더미)", count_params(model), None, True, warnings)
