"""더미 모델로 파이프라인이 끝까지 도는지 확인하는 테스트.

실행: pytest tests/
(실제 가중치 없이도 돈다. ImageNet 가중치 다운로드도 필요 없게 weights=None 모델을 쓴다.)
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.config import ConfigError, load_config, validate_config
from src.model_loader import (
    ModelLoadError,
    build_model,
    load_model,
    load_state_dict_strict,
    read_checkpoint,
    strip_module_prefix,
)
from src.predictor import NEGATIVE, POSITIVE, UNCERTAIN, Predictor, status_from_prob
from src.preprocess import build_transform, center_square_box, load_image
from src.video import FrameResult, VideoError, build_segments, process_video, summary_markdown
from src.webcam import process_webcam_frame, smooth


# ------------------------------------------------------------------ 픽스처

@pytest.fixture()
def cfg(tmp_path: Path) -> dict:
    """실제 config.yaml을 복사해 테스트용으로 CPU / 임시 폴더를 쓰게 바꾼다."""
    c = copy.deepcopy(load_config())
    c["inference"]["device"] = "cpu"
    c["inference"]["rewarm_after_idle_s"] = 0
    c["video"]["output_dir"] = str(tmp_path / "outputs")
    c["model"]["weights"] = str(tmp_path / "best_model.pth")
    return c


@pytest.fixture()
def saved_weights(cfg: dict) -> nn.Module:
    """config 구조대로 무작위 모델을 만들어 state_dict로 저장해 둔다 (팀원 가중치 흉내)."""
    torch.manual_seed(0)
    model = build_model(cfg["model"]["arch"], cfg["model"]["num_outputs"]).eval()
    torch.save(model.state_dict(), cfg["model"]["weights"])
    return model


@pytest.fixture()
def predictor(cfg: dict, saved_weights: nn.Module) -> Predictor:
    return Predictor(load_model(cfg), cfg)


def make_video(path: Path, seconds: float = 2.0, fps: int = 30, size: tuple[int, int] = (320, 240)) -> Path:
    """색이 바뀌는 합성 영상을 H.264 mp4로 만든다."""
    import imageio_ffmpeg

    w, h = size
    gen = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec="libx264", macro_block_size=2)
    gen.send(None)
    for i in range(int(seconds * fps)):
        frame = np.zeros((h, w, 3), np.uint8)
        frame[..., 0 if i < seconds * fps / 2 else 2] = 200
        gen.send(frame)
    gen.close()
    return path


# ------------------------------------------------------------------ 설정

def test_config_example_is_valid():
    validate_config(load_config())


def test_config_rejects_bad_positive_class(cfg: dict):
    cfg["model"]["positive_class"] = "plus"
    with pytest.raises(ConfigError):
        validate_config(cfg)


# ------------------------------------------------------------------ 전처리

def test_transform_shapes(cfg: dict):
    img = Image.new("RGB", (640, 480))
    assert build_transform(cfg["preprocess"])(img).shape == (3, 224, 224)
    fixed = dict(cfg["preprocess"], resize=[224, 224], center_crop=None)
    assert build_transform(fixed)(img).shape == (3, 224, 224)


def test_exif_rotation_is_applied(tmp_path: Path):
    img = Image.new("RGB", (400, 300))
    exif = img.getexif()
    exif[0x0112] = 6  # 휴대폰 세로 사진: 90° 회전 필요
    img.save(tmp_path / "rot.jpg", exif=exif)
    assert load_image(tmp_path / "rot.jpg").size == (300, 400)


def test_center_square_box():
    assert center_square_box(640, 480, 0.5) == (200, 120, 440, 360)


# ------------------------------------------------------------------ 확률 / 판정

def test_status_threshold():
    assert status_from_prob(0.9, 0.7) == POSITIVE
    assert status_from_prob(0.1, 0.7) == NEGATIVE
    assert status_from_prob(0.6, 0.7) == UNCERTAIN


def test_softmax_and_class_order(predictor: Predictor):
    probs = predictor.logits_to_probs(torch.tensor([[0.0, 2.0]]))
    assert torch.allclose(probs.sum(1), torch.ones(1))
    assert probs[0, 1] > probs[0, 0]  # 인덱스 1 = class_names[1]


def test_sigmoid_single_output(cfg: dict, saved_weights: nn.Module):
    cfg["model"]["num_outputs"] = 1
    torch.save(build_model(cfg["model"]["arch"], 1).state_dict(), cfg["model"]["weights"])
    p = Predictor(load_model(cfg), cfg)
    probs = p.logits_to_probs(torch.tensor([[0.0]]))
    assert torch.allclose(probs, torch.tensor([[0.5, 0.5]]))
    pred = p.predict(Image.new("RGB", (100, 100)))
    assert abs(sum(pred.class_probs.values()) - 1.0) < 1e-5


def test_positive_class_index_follows_config(cfg: dict, saved_weights: nn.Module):
    """class_names 순서가 반대여도 positive_class 이름으로 양극 확률을 찾는다."""
    img = Image.new("RGB", (100, 100), (255, 0, 0))
    a = Predictor(load_model(cfg), cfg).predict(img)
    cfg2 = copy.deepcopy(cfg)
    cfg2["model"]["class_names"] = ["positive", "negative"]
    b = Predictor(load_model(cfg2), cfg2).predict(img)
    assert abs(a.positive_prob - (1.0 - b.positive_prob)) < 1e-5


def test_predict_matches_raw_model(predictor: Predictor, saved_weights: nn.Module, cfg: dict):
    """로드한 가중치가 저장한 모델과 똑같이 동작하는지 (strict 로드 확인)."""
    img = Image.new("RGB", (300, 200), (10, 200, 30))
    x = build_transform(cfg["preprocess"])(img).unsqueeze(0)
    with torch.inference_mode():
        expected = torch.softmax(saved_weights(x), 1)[0, 1].item()
    pred = predictor.predict(img)
    assert abs(pred.positive_prob - expected) < 1e-5
    assert pred.latency_ms > 0


# ------------------------------------------------------------------ 모델 로드

def test_missing_weights_falls_back_to_dummy(cfg: dict):
    lm = load_model(cfg)  # 파일을 만들지 않음
    assert lm.is_dummy and lm.warnings


def test_dataparallel_prefix_is_stripped(cfg: dict, saved_weights: nn.Module):
    sd = {f"module.{k}": v for k, v in saved_weights.state_dict().items()}
    torch.save(sd, cfg["model"]["weights"])
    assert not load_model(cfg).is_dummy
    assert "fc.weight" in strip_module_prefix(sd)


def test_wrapped_checkpoint_dict(cfg: dict, saved_weights: nn.Module):
    torch.save({"epoch": 3, "model_state_dict": saved_weights.state_dict()}, cfg["model"]["weights"])
    assert not load_model(cfg).is_dummy


def test_sequential_head_mismatch_is_reported(cfg: dict):
    """팀원이 fc를 Sequential(Dropout, Linear)로 바꾼 경우: 조용히 넘어가지 않고 키를 알려 준다."""
    model = build_model("resnet18", 2)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 2))
    with pytest.raises(ModelLoadError, match="fc.1.weight"):
        load_state_dict_strict(build_model("resnet18", 2), model.state_dict())


def test_wrong_num_outputs_is_reported(cfg: dict, saved_weights: nn.Module):
    cfg["model"]["num_outputs"] = 1
    with pytest.raises(ModelLoadError, match="모양이 다른 키"):
        load_model(cfg)


def test_full_model_pickle_needs_trust(cfg: dict, saved_weights: nn.Module):
    torch.save(saved_weights, cfg["model"]["weights"])
    with pytest.raises(ModelLoadError, match="trust_full_model"):
        read_checkpoint(Path(cfg["model"]["weights"]), trust_full_model=False)
    cfg["model"]["trust_full_model"] = True
    assert not load_model(cfg).is_dummy


# ------------------------------------------------------------------ 영상

def test_video_end_to_end(tmp_path: Path, predictor: Predictor, cfg: dict):
    video = make_video(tmp_path / "in.mp4", seconds=2.0, fps=30)
    calls = []
    result = process_video(video, predictor, cfg, center_crop=True, progress=lambda f, d: calls.append(f))

    assert result.output_path.exists() and result.output_path.stat().st_size > 0
    step = round(30 / cfg["video"]["sample_fps"])
    assert len(result.frames) == int(np.ceil(60 / step))
    assert result.segments[0].start_s == 0.0
    assert abs(result.segments[-1].end_s - 2.0) < 0.05
    assert calls and max(calls) <= 1.0
    assert "구간" in summary_markdown(result, cfg["display"])

    import cv2
    cap = cv2.VideoCapture(str(result.output_path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    cap.release()


def test_long_video_is_truncated(tmp_path: Path, predictor: Predictor, cfg: dict):
    cfg["video"]["max_seconds"] = 1
    result = process_video(make_video(tmp_path / "long.mp4", seconds=2.0), predictor, cfg)
    assert result.truncated and result.notes
    assert result.processed_s == pytest.approx(1.0, abs=0.05)


def test_broken_video_raises_korean_error(tmp_path: Path, predictor: Predictor, cfg: dict):
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    with pytest.raises(VideoError):
        process_video(bad, predictor, cfg)


def test_build_segments():
    frames = [FrameResult(t, p, s, 1.0) for t, p, s in
              [(0.0, 0.9, POSITIVE), (0.2, 0.95, POSITIVE), (0.4, 0.1, NEGATIVE), (0.6, 0.6, UNCERTAIN)]]
    segs = build_segments(frames, 0.8)
    assert [s.status for s in segs] == [POSITIVE, NEGATIVE, UNCERTAIN]
    assert (segs[0].start_s, segs[0].end_s) == (0.0, 0.4)
    assert segs[-1].end_s == 0.8


# ------------------------------------------------------------------ 웹캠

def test_smoothing_window():
    hist, avg = smooth([0.0, 0.0, 1.0], 1.0, window=3)
    assert hist == [0.0, 1.0, 1.0] and avg == pytest.approx(2 / 3)


def test_webcam_frame_rgba(predictor: Predictor, cfg: dict):
    frame = np.zeros((240, 320, 4), np.uint8)
    out, pred, hist = process_webcam_frame(frame, None, predictor, cfg, font_path=None)
    assert out.shape == (240, 320, 3) and len(hist) == 1
    assert pred.status in (POSITIVE, NEGATIVE, UNCERTAIN)


# ------------------------------------------------------------------ 독립 검토에서 나온 회귀 테스트

@pytest.mark.parametrize("trust", [False, True])
def test_corrupt_weights_raise_model_load_error(cfg: dict, trust: bool):
    """손상된 파일은 trust 설정과 무관하게 ModelLoadError (앱이 죽지 않고, '전체 모델' 안내로 오도하지 않음)."""
    Path(cfg["model"]["weights"]).write_bytes(b"garbage, not a checkpoint")
    cfg["model"]["trust_full_model"] = trust
    with pytest.raises(ModelLoadError, match="손상"):
        load_model(cfg)


def test_full_model_output_size_is_checked(cfg: dict, saved_weights: nn.Module):
    """전체 모델(출력 2개)을 num_outputs: 1로 설정하면 조용히 틀리지 않고 멈춘다."""
    torch.save(saved_weights, cfg["model"]["weights"])
    cfg["model"]["trust_full_model"] = True
    cfg["model"]["num_outputs"] = 1
    with pytest.raises(ModelLoadError, match="출력 개수"):
        load_model(cfg)


def test_short_segments_are_merged():
    """임계값 근처에서 흔들리는 0.2초 조각은 이웃 구간에 흡수된다."""
    seq = [POSITIVE] * 10 + [UNCERTAIN] + [POSITIVE] * 5 + [NEGATIVE] * 10
    frames = [FrameResult(i * 0.2, 0.5, s, 1.0) for i, s in enumerate(seq)]
    segs = build_segments(frames, len(seq) * 0.2, min_segment_s=0.6)
    assert [s.status for s in segs] == [POSITIVE, NEGATIVE]
    assert segs[0].end_s == pytest.approx(3.2) and segs[1].end_s == pytest.approx(5.2)
    assert len(build_segments(frames, len(seq) * 0.2, min_segment_s=0)) == 4  # 끄면 그대로


def test_very_flat_video_does_not_crash(tmp_path: Path, predictor: Predictor, cfg: dict):
    """띠 높이가 프레임보다 커지는 납작한 영상도 처리된다."""
    video = make_video(tmp_path / "flat.mp4", seconds=0.5, size=(640, 32))
    assert process_video(video, predictor, cfg).frames
