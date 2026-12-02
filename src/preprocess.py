"""학습 때와 동일한 전처리.

⚠ 이 파일의 transform은 팀원의 "검증용" transform과 반드시 같아야 한다.
   리사이즈 방식이나 정규화 값이 다르면 데모 정확도가 크게 떨어진다.
   값은 코드에 박지 않고 config.yaml의 preprocess 항목에서 읽는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms


def build_transform(pre_cfg: dict[str, Any]) -> transforms.Compose:
    """config의 preprocess 항목으로 torchvision transform을 만든다.

    - resize가 정수 → Resize(256) (짧은 변 기준, 비율 유지)
    - resize가 [h, w] → Resize((h, w)) (비율 무시하고 고정 크기)
    - center_crop이 있으면 그 뒤에 CenterCrop
    """
    resize = pre_cfg["resize"]
    steps: list[Any] = []
    if isinstance(resize, (list, tuple)):
        steps.append(transforms.Resize(tuple(int(v) for v in resize)))
    else:
        steps.append(transforms.Resize(int(resize)))
    if pre_cfg.get("center_crop"):
        steps.append(transforms.CenterCrop(int(pre_cfg["center_crop"])))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=pre_cfg["mean"], std=pre_cfg["std"]),
    ]
    return transforms.Compose(steps)


def load_image(source: str | Path | Image.Image | np.ndarray) -> Image.Image:
    """파일 경로 / PIL / RGB numpy 배열을 RGB PIL 이미지로 통일한다.

    휴대폰 사진은 EXIF 회전 정보를 반영(exif_transpose)한다.
    numpy 배열은 Gradio가 주는 RGB 배열로 간주한다 (OpenCV BGR은 bgr_to_pil 사용).
    """
    if isinstance(source, np.ndarray):
        return Image.fromarray(_ensure_uint8_rgb(source))
    if isinstance(source, (str, Path)):
        img = Image.open(source)
        img.load()
    else:
        img = source
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def bgr_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    """OpenCV BGR 프레임을 RGB PIL 이미지로 바꾼다. (BGR 그대로 넣으면 색이 뒤바뀜)"""
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def center_square_box(width: int, height: int, ratio: float) -> tuple[int, int, int, int]:
    """화면 가운데 정사각형 영역 (x1, y1, x2, y2). 한 변 = 짧은 변 × ratio."""
    ratio = min(max(float(ratio), 0.05), 1.0)
    side = int(min(width, height) * ratio)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return x1, y1, x1 + side, y1 + side


def crop_center(img: Image.Image, ratio: float) -> Image.Image:
    """가운데 정사각형만 잘라 낸다 (가이드 박스 / 가운데 판별 옵션)."""
    return img.crop(center_square_box(img.width, img.height, ratio))


def to_tensor_batch(img: Image.Image, transform: transforms.Compose) -> torch.Tensor:
    """PIL 이미지 → (1, 3, H, W) 텐서."""
    return transform(img).unsqueeze(0)


def _ensure_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """흑백/RGBA/float 배열을 uint8 RGB로 맞춘다."""
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr
