"""잘못된 입력에도 앱이 죽지 않고 한국어 안내를 띄우는지 — 실제 Gradio 서버를 띄워 확인한다.

핸들러만 직접 부르면 Gradio가 핸들러 앞에서 하는 전처리(이미지 파일 열기 등)를 건너뛰게 된다.
그래서 앱을 테스트 포트에 띄우고 gradio_client로 브라우저처럼 파일을 올린다.

확인하는 것
1. 이미지 탭: 이미지가 아닌 파일(txt, 깨진 jpg, mp4), 빈 입력
2. 영상 탭: 빈 영상(0바이트), 영상이 아닌 파일, 30초 넘는 영상(앞 30초만 처리 + 안내)
3. 모델 파일이 없을 때: 더미 모델 + 경고 배너로 앱이 뜨고 판별도 된다
4. 모델 파일이 깨졌을 때: 앱은 뜨고, 판별 요청에는 한국어 안내
"""

from __future__ import annotations

import copy
import logging
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
import torch

pytest.importorskip("gradio_client")
from gradio_client import Client, handle_file  # noqa: E402
from gradio_client.exceptions import AppError  # noqa: E402

import app  # noqa: E402
from src.config import load_config  # noqa: E402
from src.model_loader import build_model  # noqa: E402
from src.predictor import Predictor  # noqa: E402

SAMPLE_JPG = Path(__file__).resolve().parents[1] / "samples" / "20261125_230229.jpg"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_video(path: Path, seconds: float, fps: int = 10) -> Path:
    import imageio_ffmpeg

    gen = imageio_ffmpeg.write_frames(str(path), (64, 48), fps=fps, codec="libx264", macro_block_size=2)
    gen.send(None)
    for _ in range(int(seconds * fps)):
        gen.send(np.full((48, 64, 3), 120, np.uint8))
    gen.close()
    return path


def _base_cfg(tmp: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["inference"]["device"] = "cpu"
    cfg["inference"]["rewarm_after_idle_s"] = 0
    cfg["video"]["output_dir"] = str(tmp / "outputs")
    cfg["video"]["debug_crop_every_s"] = 0
    (tmp / "outputs").mkdir(parents=True, exist_ok=True)
    return cfg


@contextmanager
def running_app(cfg: dict, tmp: Path) -> Iterator[tuple[Client, object, bool]]:
    """main()과 같은 순서로 모델을 준비하고 앱을 띄운다."""
    lm, failed = app.prepare_model(cfg)
    demo = app.build_app(cfg, Predictor(lm, cfg), lm, failed)
    port = _free_port()
    demo.queue().launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
                        show_error=True, allowed_paths=[str(tmp)])
    try:
        yield Client(f"http://127.0.0.1:{port}/", verbose=False), lm, failed
    finally:
        demo.close()


def _error_of(client: Client, *args, api_name: str) -> str:
    """요청이 실패해야 하는 경우: 화면에 뜨는 오류 문구를 돌려준다."""
    with pytest.raises(AppError) as ei:
        client.predict(*args, api_name=api_name)
    return str(ei.value)


# ------------------------------------------------------------------ 정상 모델 (무작위 가중치)

@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("inputs")
    (d / "note.txt").write_text("hello", encoding="utf-8")
    (d / "fake.jpg").write_bytes(b"this is not a jpeg")
    (d / "empty.mp4").write_bytes(b"")
    (d / "fake.mp4").write_text("not a video", encoding="utf-8")
    return {
        "txt": d / "note.txt",
        "fake_jpg": d / "fake.jpg",
        "empty_mp4": d / "empty.mp4",
        "fake_mp4": d / "fake.mp4",
        "ok_mp4": _make_video(d / "ok.mp4", 1.0),
        "long_mp4": _make_video(d / "long35.mp4", 35.0),
    }


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> Iterator[Client]:
    tmp = tmp_path_factory.mktemp("app")
    cfg = _base_cfg(tmp)
    cfg["model"]["weights"] = str(tmp / "w.pth")
    torch.manual_seed(0)
    torch.save(build_model(cfg["model"]["arch"], cfg["model"]["num_outputs"]).state_dict(), cfg["model"]["weights"])
    logging.getLogger("app").setLevel(logging.CRITICAL)
    with running_app(cfg, tmp) as (c, lm, failed):
        assert not failed and not lm.is_dummy
        yield c


@pytest.mark.parametrize("key", ["txt", "fake_jpg", "ok_mp4"])
def test_image_tab_rejects_non_image_in_korean(client: Client, files: dict, key: str):
    msg = _error_of(client, handle_file(str(files[key])), False, api_name="/on_image")
    assert msg == app.IMAGE_OPEN_ERROR  # 영어 "Could not preprocess input component" 가 아니라


def test_image_tab_empty_input(client: Client):
    assert "이미지를 먼저 올리거나" in _error_of(client, None, False, api_name="/on_image")


def test_image_tab_still_works_after_errors(client: Client):
    """오류 뒤에도 서버가 살아 있고 정상 이미지는 판별된다."""
    card, label, latency = client.predict(handle_file(str(SAMPLE_JPG)), False, api_name="/on_image")
    assert "ms" in latency and label["label"]


@pytest.mark.parametrize("key", ["empty_mp4", "fake_mp4", "txt"])
def test_video_tab_rejects_bad_file_in_korean(client: Client, files: dict, key: str):
    msg = _error_of(client, handle_file(str(files[key])), True, api_name="/on_video")
    assert msg == app.VIDEO_OPEN_ERROR


def test_video_tab_empty_input(client: Client):
    assert "영상을 먼저 올려" in _error_of(client, None, True, api_name="/on_video")


def test_video_over_30s_is_truncated_with_notice(client: Client, files: dict):
    out_video, _plot, summary = client.predict(handle_file(str(files["long_mp4"])), True, api_name="/on_video")
    assert Path(out_video["video"] if isinstance(out_video, dict) else out_video).exists()
    assert "처리 길이: **30.0초**" in summary
    assert "30초보다 길어 앞부분 30.0초만 처리했습니다" in summary


# ------------------------------------------------------------------ 모델 파일 문제

def test_missing_model_file_runs_dummy_with_korean_warning(tmp_path: Path):
    cfg = _base_cfg(tmp_path)
    cfg["model"]["weights"] = str(tmp_path / "없는파일.pth")
    with running_app(cfg, tmp_path) as (c, lm, failed):
        assert lm.is_dummy and not failed
        assert any("가중치 파일이 없습니다" in w and "더미 모델로 실행 중" in w for w in lm.warnings)
        _card, label, _ = c.predict(handle_file(str(SAMPLE_JPG)), False, api_name="/on_image")
        assert label["label"]  # 앱은 죽지 않고 (의미 없는) 결과를 낸다


def test_corrupt_model_file_blocks_prediction_in_korean(tmp_path: Path):
    cfg = _base_cfg(tmp_path)
    bad = tmp_path / "broken.pth"
    bad.write_bytes(b"not a checkpoint")
    cfg["model"]["weights"] = str(bad)
    with running_app(cfg, tmp_path) as (c, lm, failed):
        assert failed
        msg = _error_of(c, handle_file(str(SAMPLE_JPG)), False, api_name="/on_image")
        assert "가중치를 불러오지 못해 판별할 수 없습니다" in msg
