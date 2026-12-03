"""건전지 극성(+/−) 판별 웹앱 — Gradio 진입점.

실행: python app.py  →  http://127.0.0.1:7860
"""

from __future__ import annotations

import logging
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import PROJECT_ROOT, ConfigError, load_config, resolve_path
from src.model_loader import LoadedModel, ModelLoadError, load_dummy, load_model, select_device
from src.predictor import Prediction, Predictor
from src.preprocess import crop_center, load_image
from src.ui_utils import (
    APP_CSS,
    find_korean_font,
    label_dict,
    model_info_html,
    placeholder_card_html,
    result_card_html,
    warning_banner_html,
)
from src.video import VideoError, process_video, summary_markdown, timeline_figure
from src.webcam import process_webcam_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("app")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SAMPLES_DIR = PROJECT_ROOT / "samples"


# ------------------------------------------------------------------ 모델 준비 (앱 시작 시 1회)

def prepare_model(cfg: dict[str, Any]) -> tuple[LoadedModel, bool]:
    """모델을 한 번만 로드한다.

    가중치 로드에 실패하면 앱은 띄우되(오류 배너 표시) 판별은 막는다.
    무작위 분류층으로 그럴듯한 결과를 내면 안 되기 때문이다 (CLAUDE.md 4장: 키가 안 맞으면 멈춘다).
    더미 모델은 화면 구성을 위해 자리만 채운다.

    반환: (LoadedModel, 로드 실패 여부)
    """
    try:
        return load_model(cfg), False
    except ModelLoadError as e:
        log.error("가중치 로드 실패:\n%s", e)
        device = select_device(cfg["inference"].get("device", "auto"))
        lm = load_dummy(device, int(cfg["model"]["num_outputs"]), reason="가중치 로드 실패")
        lm.warnings = [f"가중치를 불러오지 못해 판별을 막아 두었습니다. 아래 원인을 고친 뒤 앱을 다시 실행해 주세요.\n{e}"]
        return lm, True


IMAGE_OPEN_ERROR = "이미지 파일을 열 수 없습니다. jpg / png 같은 사진 파일인지 확인해 주세요."
VIDEO_OPEN_ERROR = "영상 파일을 열 수 없습니다. mp4 / mov 형식인지 확인해 주세요."


def korean_preprocess_errors(component: gr.components.Component, message: str) -> gr.components.Component:
    """입력 컴포넌트의 전처리 실패를 한국어 안내로 바꾼다.

    gr.Image는 핸들러(on_image)가 호출되기 전에 Gradio가 직접 PIL로 파일을 연다.
    그래서 txt·깨진 jpg·영상 파일을 올리면 우리 try/except에 닿기 전에
    영어 오류("Could not preprocess input component ...")가 뜬다.
    Gradio는 전처리 중 gr.Error는 그대로 화면에 보여 주므로, 여기서 gr.Error로 바꿔 던진다.
    """
    original = component.preprocess

    def preprocess(payload: Any) -> Any:
        try:
            return original(payload)
        except gr.Error:
            raise
        except Exception as e:
            log.warning("입력 전처리 실패 (%s): %s", type(component).__name__, e)
            raise gr.Error(message) from e

    component.preprocess = preprocess  # type: ignore[method-assign]
    return component


def list_samples(exts: set[str]) -> list[str]:
    """samples/ 폴더에서 해당 확장자 파일 목록 (gr.Examples용)."""
    if not SAMPLES_DIR.exists():
        return []
    return sorted(str(p) for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in exts)


# ------------------------------------------------------------------ 앱 구성

def build_app(cfg: dict[str, Any], predictor: Predictor, lm: LoadedModel, load_failed: bool) -> gr.Blocks:
    """탭 3개(이미지 / 영상 / 웹캠)짜리 Gradio 앱을 만든다."""
    disp = cfg["display"]
    thr = predictor.threshold
    crop_cfg = cfg.get("crop", {})
    crop_ratio = float(crop_cfg.get("center_ratio", 0.6))
    wcfg = cfg.get("webcam", {})
    window = max(1, int(wcfg.get("smoothing_window", 5)))
    font_path = find_korean_font(disp.get("font_path"))
    blocked_msg = "가중치를 불러오지 못해 판별할 수 없습니다. 화면 상단의 빨간 안내를 확인하고 config.yaml / weights를 고친 뒤 앱을 다시 실행해 주세요."

    def ensure_ready() -> None:
        """가중치 로드에 실패했다면 판별 요청을 거부한다."""
        if load_failed:
            raise gr.Error(blocked_msg)

    # -------------------------------------------------------------- 탭 1: 이미지
    def on_image(path: str | None, use_crop: bool):
        if not path:
            raise gr.Error("이미지를 먼저 올리거나 웹캠으로 찍어 주세요.")
        ensure_ready()
        try:
            img = load_image(path)
        except (UnidentifiedImageError, OSError) as e:
            raise gr.Error(IMAGE_OPEN_ERROR) from e
        if use_crop:
            img = crop_center(img, crop_ratio)
        pred = _safe_predict(predictor, img)
        return result_card_html(pred, disp, thr), label_dict(pred, disp), f"{pred.latency_ms:.1f} ms"

    def on_image_or_reset(path: str | None, use_crop: bool):
        if not path:
            return placeholder_card_html(), None, ""
        return on_image(path, use_crop)

    # -------------------------------------------------------------- 탭 2: 영상
    def on_video(path: str | None, use_crop: bool, progress=gr.Progress()):
        if not path:
            raise gr.Error("영상을 먼저 올려 주세요.")
        ensure_ready()
        progress(0, desc="영상 여는 중")
        try:
            r = process_video(path, predictor, cfg, center_crop=use_crop,
                              progress=lambda f, d: progress(f, desc=d))
        except VideoError as e:
            raise gr.Error(str(e)) from e
        except Exception as e:  # 예상 못 한 오류도 앱은 죽지 않게
            log.exception("영상 처리 오류")
            raise gr.Error(f"영상 처리 중 오류가 발생했습니다: {type(e).__name__}: {e}") from e
        for note in r.notes:
            gr.Warning(note)
        return str(r.output_path), timeline_figure(r, disp, thr), summary_markdown(r, disp)

    # -------------------------------------------------------------- 탭 3: 웹캠
    def on_stream(frame: np.ndarray | None, history: list[float] | None):
        if frame is None:
            return None, placeholder_card_html("웹캠을 켜 주세요"), []
        if load_failed:  # 스트림은 매 프레임 호출되므로 팝업 대신 카드로 안내
            return frame, placeholder_card_html(blocked_msg), []
        try:
            out, smoothed, history = process_webcam_frame(frame, history, predictor, cfg, font_path)
        except Exception as e:  # 스트리밍 중 오류로 앱이 멈추지 않게
            log.exception("웹캠 프레임 처리 오류")
            raise gr.Error(f"웹캠 프레임 처리 중 오류: {type(e).__name__}: {e}") from e
        return out, result_card_html(smoothed, disp, thr), history

    # -------------------------------------------------------------- 화면
    with gr.Blocks(title="건전지 극성 판별기", analytics_enabled=False) as demo:
        gr.Markdown("# 🔋 건전지 극성(+/−) 판별기\n건전지 단면 사진·영상을 넣으면 **양극(+)** 인지 **음극(−)** 인지 딥러닝 모델이 판별합니다.")
        gr.HTML(model_info_html(lm))
        if lm.warnings:
            gr.HTML(warning_banner_html(lm.warnings, is_error=load_failed))

        with gr.Tabs():
            with gr.Tab("📷 이미지 판별"):
                with gr.Row():
                    with gr.Column():
                        img_in = korean_preprocess_errors(
                            gr.Image(type="filepath", sources=["upload", "webcam", "clipboard"],
                                     label="건전지 단면 이미지", height=360, elem_id="image-input"),
                            IMAGE_OPEN_ERROR)
                        img_crop = gr.Checkbox(label=f"가운데 영역만 판별 (짧은 변의 {crop_ratio:.0%})",
                                               value=bool(crop_cfg.get("image_default", False)))
                        img_btn = gr.Button("판별하기", variant="primary")
                    with gr.Column():
                        img_card = gr.HTML(placeholder_card_html())
                        img_label = gr.Label(label="클래스별 확률", num_top_classes=2, show_heading=False)
                        img_latency = gr.Textbox(label="추론 시간", interactive=False)
                samples = list_samples(IMAGE_EXTS)
                if samples:
                    gr.Examples(samples, inputs=img_in, label="예시 이미지 (클릭하면 바로 입력)")
                img_outputs = [img_card, img_label, img_latency]
                img_btn.click(on_image, [img_in, img_crop], img_outputs)
                # 업로드·예시 클릭·웹캠 촬영 시 바로 판별, 이미지를 지우면 결과도 초기화
                img_in.change(on_image_or_reset, [img_in, img_crop], img_outputs)
                img_crop.change(on_image_or_reset, [img_in, img_crop], img_outputs)

            with gr.Tab("🎬 영상 판별"):
                gr.Markdown(
                    f"휴대폰으로 찍은 영상(mp4 / mov)을 올리면 초당 {cfg['video']['sample_fps']}장씩 판별해 "
                    f"라벨을 입힌 결과 영상을 만듭니다. 최대 {cfg['video'].get('max_seconds', 30)}초까지 처리합니다.  \n"
                    "촬영 요령: 건전지 단면을 **화면 가운데에 크게** 담아 주세요. 기본으로 가운데 영역만 잘라서 판별합니다."
                )
                with gr.Row():
                    with gr.Column():
                        vid_in = korean_preprocess_errors(
                            gr.Video(label="입력 영상", sources=["upload", "webcam"], height=360, elem_id="video-input"),
                            VIDEO_OPEN_ERROR)
                        vid_crop = gr.Checkbox(label=f"가운데 영역만 판별 (짧은 변의 {crop_ratio:.0%}, 노란 박스)",
                                               value=bool(crop_cfg.get("video_default", True)))
                        vid_btn = gr.Button("영상 판별하기", variant="primary")
                    with gr.Column():
                        vid_out = gr.Video(label="결과 영상", height=360, autoplay=True, interactive=False)
                vid_plot = gr.Plot(label="시간대별 양극(+) 확률")
                vid_summary = gr.Markdown(elem_classes="summary-table")
                samples = list_samples(VIDEO_EXTS)
                if samples:
                    gr.Examples(samples, inputs=vid_in, label="예시 영상")
                vid_btn.click(on_video, [vid_in, vid_crop], [vid_out, vid_plot, vid_summary])

            with gr.Tab("🎥 실시간 웹캠"):
                gr.Markdown("웹캠으로 건전지 단면을 비추면 실시간으로 판별합니다. **가운데 박스 안**에 단면을 맞춰 주세요. "
                            f"결과는 최근 {window}프레임 평균입니다.")
                history = gr.State([])
                with gr.Row():
                    with gr.Column():
                        cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="웹캠", height=400)
                    with gr.Column():
                        cam_out = gr.Image(label="판별 화면", show_label=False, height=400, interactive=False)
                        cam_card = gr.HTML(placeholder_card_html("웹캠을 켜 주세요"))
                cam_in.stream(on_stream, [cam_in, history], [cam_out, cam_card, history],
                              stream_every=float(wcfg.get("stream_every", 0.2)), show_progress="hidden")
    return demo


def _safe_predict(predictor: Predictor, img: Image.Image) -> Prediction:
    """예측 중 오류(GPU 메모리 부족 등)를 한국어 메시지로 바꾼다."""
    try:
        return predictor.predict(img)
    except Exception as e:
        log.exception("예측 오류")
        raise gr.Error(f"예측 중 오류가 발생했습니다: {type(e).__name__}: {e}") from e


def main() -> None:
    try:
        cfg = load_config()
    except ConfigError as e:
        log.error("설정 파일 오류: %s", e)
        raise SystemExit(f"[설정 오류] {e}\nconfig.yaml을 고친 뒤 다시 실행해 주세요.") from None
    lm, failed = prepare_model(cfg)
    predictor = Predictor(lm, cfg)
    predictor.warmup(int(cfg["inference"].get("warmup_runs", 3)))
    log.info("모델 준비 완료: %s / %s / 파라미터 %.2fM", lm.arch, lm.device, lm.num_params / 1e6)

    out_dir = resolve_path(cfg["video"].get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = build_app(cfg, predictor, lm, failed)
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,  # Gradio 단계에서 난 오류(깨진 이미지 파일 등)도 화면에 원인 표시
        theme=gr.themes.Soft(),
        css=APP_CSS,
        allowed_paths=[str(out_dir), str(SAMPLES_DIR)],
    )


if __name__ == "__main__":
    main()
