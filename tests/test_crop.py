"""영상 탭 / 웹캠 탭이 가이드 박스 영역만 잘라서 모델에 넣는지 확인한다.

학습 이미지는 건전지가 화면 대부분을 차지하는 224x224라서,
프레임 전체를 넣으면 배경 비중이 커져 틀리기 쉽다 (CLAUDE.md 4장, 6장).
predictor.predict를 감싸서 실제로 모델에 들어간 이미지를 기록해 확인한다.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.config import load_config
from src.model_loader import build_model, load_model
from src.predictor import Predictor
from src.preprocess import center_square_box
from src.video import process_video
from src.webcam import process_webcam_frame

INSIDE = (200, 30, 30)    # 가이드 박스 안 색 (빨강)
OUTSIDE = (30, 30, 200)   # 박스 밖 배경 색 (파랑)


@pytest.fixture()
def cfg(tmp_path: Path) -> dict:
    c = copy.deepcopy(load_config())
    c["inference"]["device"] = "cpu"
    c["inference"]["rewarm_after_idle_s"] = 0
    c["video"]["output_dir"] = str(tmp_path / "outputs")
    c["model"]["weights"] = str(tmp_path / "w.pth")
    torch.manual_seed(0)
    torch.save(build_model(c["model"]["arch"], c["model"]["num_outputs"]).state_dict(), c["model"]["weights"])
    return c


@pytest.fixture()
def spy(cfg: dict) -> tuple[Predictor, list[Image.Image]]:
    """predict에 들어간 이미지를 모두 기록하는 예측기."""
    predictor = Predictor(load_model(cfg), cfg)
    seen: list[Image.Image] = []
    original = predictor.predict

    def recording_predict(img: Image.Image):
        seen.append(img.copy())
        return original(img)

    predictor.predict = recording_predict  # type: ignore[method-assign]
    return predictor, seen


def boxed_frame(w: int, h: int, ratio: float) -> np.ndarray:
    """가이드 박스 안은 INSIDE, 밖은 OUTSIDE 색인 RGB 프레임."""
    frame = np.empty((h, w, 3), np.uint8)
    frame[:] = OUTSIDE
    x1, y1, x2, y2 = center_square_box(w, h, ratio)
    frame[y1:y2, x1:x2] = INSIDE
    return frame


def assert_only_box(img: Image.Image, w: int, h: int, ratio: float, tol: float) -> None:
    """모델 입력이 박스 크기의 정사각형이고, 박스 안 색만 담고 있는지."""
    x1, y1, x2, y2 = center_square_box(w, h, ratio)
    assert img.size == (x2 - x1, y2 - y1)
    arr = np.asarray(img.convert("RGB")).reshape(-1, 3).astype(float)
    # 박스 밖(파랑)이 섞였다면 평균이 파랑 쪽으로 끌려간다
    assert np.abs(arr.mean(axis=0) - INSIDE).max() < tol


# ------------------------------------------------------------------ 기본값

def test_video_crop_is_default_on():
    """영상 탭 '가운데 영역만 판별' 체크박스 기본값이 켜져 있어야 한다."""
    assert load_config()["crop"]["video_default"] is True


def test_app_reads_video_crop_default():
    """app.py가 체크박스 기본값을 하드코딩하지 않고 config에서 읽는지."""
    src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert 'crop_cfg.get("video_default"' in src


# ------------------------------------------------------------------ 영상 탭

def test_video_feeds_only_guide_box(tmp_path: Path, cfg: dict, spy):
    import imageio_ffmpeg

    predictor, seen = spy
    w, h, ratio = 320, 240, float(cfg["crop"]["center_ratio"])
    path = tmp_path / "boxed.mp4"
    gen = imageio_ffmpeg.write_frames(str(path), (w, h), fps=10, codec="libx264", macro_block_size=2)
    gen.send(None)
    for _ in range(10):
        gen.send(boxed_frame(w, h, ratio))
    gen.close()

    process_video(path, predictor, cfg, center_crop=True)
    assert seen
    for img in seen:
        assert_only_box(img, w, h, ratio, tol=25)  # H.264 압축으로 경계가 약간 번진다


def test_video_without_crop_feeds_full_frame(tmp_path: Path, cfg: dict, spy):
    """체크박스를 끄면 전체 프레임이 들어간다 (옵션이 실제로 동작하는지 대조군)."""
    import imageio_ffmpeg

    predictor, seen = spy
    w, h = 320, 240
    path = tmp_path / "full.mp4"
    gen = imageio_ffmpeg.write_frames(str(path), (w, h), fps=10, codec="libx264", macro_block_size=2)
    gen.send(None)
    for _ in range(10):
        gen.send(boxed_frame(w, h, 0.6))
    gen.close()

    process_video(path, predictor, cfg, center_crop=False)
    assert seen and all(img.size == (w, h) for img in seen)


# ------------------------------------------------------------------ 웹캠 탭

@pytest.mark.parametrize("size", [(640, 480), (480, 640)], ids=["landscape", "portrait"])
def test_webcam_feeds_only_guide_box(cfg: dict, spy, size: tuple[int, int]):
    predictor, seen = spy
    w, h = size
    ratio = float(cfg["webcam"]["guide_box_ratio"])
    process_webcam_frame(boxed_frame(w, h, ratio), None, predictor, cfg, None)
    assert len(seen) == 1
    assert_only_box(seen[0], w, h, ratio, tol=1)  # 무손실이라 정확히 같아야 한다


# ------------------------------------------------------------------ 디버그 크롭 저장

def test_debug_crops_saved_every_second(tmp_path: Path, cfg: dict, spy):
    """debug_crop_every_s마다 모델 입력(crop.png)과 박스를 그린 전체 프레임(frame.jpg)이 저장된다."""
    import imageio_ffmpeg

    predictor, seen = spy
    w, h, ratio = 320, 240, float(cfg["crop"]["center_ratio"])
    cfg["video"]["debug_crops_dir"] = "debug_crops"
    cfg["video"]["debug_crop_every_s"] = 1.0
    path = tmp_path / "dbg.mp4"
    gen = imageio_ffmpeg.write_frames(str(path), (w, h), fps=10, codec="libx264", macro_block_size=2)
    gen.send(None)
    for _ in range(25):  # 2.5초 → 0, 1, 2초에 저장
        gen.send(boxed_frame(w, h, ratio))
    gen.close()

    r = process_video(path, predictor, cfg, center_crop=True)
    folder = Path(cfg["video"]["output_dir"]) / "debug_crops" / r.output_path.stem
    crops = sorted(folder.glob("*_crop.png"))
    assert [c.name[:7] for c in crops] == ["t000.0s", "t001.0s", "t002.0s"]
    assert len(list(folder.glob("*_frame.jpg"))) == 3
    # 저장된 크롭 = 모델에 들어간 이미지 그대로
    assert np.array_equal(np.asarray(Image.open(crops[0])), np.asarray(seen[0]))


def test_debug_crops_off_when_zero(tmp_path: Path, cfg: dict, spy):
    predictor, _ = spy
    cfg["video"]["debug_crop_every_s"] = 0
    import imageio_ffmpeg

    path = tmp_path / "off.mp4"
    gen = imageio_ffmpeg.write_frames(str(path), (64, 48), fps=10, codec="libx264", macro_block_size=2)
    gen.send(None)
    for _ in range(5):
        gen.send(boxed_frame(64, 48, 0.6))
    gen.close()
    process_video(path, predictor, cfg, center_crop=True)
    assert not (Path(cfg["video"]["output_dir"]) / "debug_crops").exists()
