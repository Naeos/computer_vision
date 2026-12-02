"""실시간 웹캠 프레임 1장 처리: 가이드 박스 안만 예측 → 이동 평균 → 화면에 표시."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .predictor import Prediction, Predictor, status_from_prob
from .preprocess import center_square_box
from .ui_utils import draw_box, draw_caption, overlay_text, render_banner, status_color

GUIDE_TEXT = "건전지 단면을 이 안에 맞춰 주세요"


def smooth(history: list[float] | None, new_prob: float, window: int) -> tuple[list[float], float]:
    """최근 window개 양극 확률의 평균 (프레임마다 결과가 깜빡이지 않도록)."""
    history = ((history or []) + [float(new_prob)])[-max(1, window):]
    return history, float(np.mean(history))


def process_webcam_frame(
    frame: np.ndarray,
    history: list[float] | None,
    predictor: Predictor,
    cfg: dict[str, Any],
    font_path: str | None,
) -> tuple[np.ndarray, Prediction, list[float]]:
    """RGB 웹캠 프레임 → (표시용 프레임, 이동 평균 예측, 갱신된 history)."""
    disp, wcfg = cfg["display"], cfg.get("webcam", {})
    rgb = np.ascontiguousarray(frame[:, :, :3])  # RGBA로 올 때 대비
    h, w = rgb.shape[:2]
    box = center_square_box(w, h, float(wcfg.get("guide_box_ratio", 0.6)))
    x1, y1, x2, y2 = box

    pred = predictor.predict(Image.fromarray(rgb[y1:y2, x1:x2]))  # 가이드 박스 안만 예측
    history, avg = smooth(history, pred.positive_prob, int(wcfg.get("smoothing_window", 5)))
    smoothed = Prediction(
        class_probs={}, positive_prob=avg, status=status_from_prob(avg, predictor.threshold),
        confidence=max(avg, 1.0 - avg), latency_ms=pred.latency_ms,
    )

    color = status_color(smoothed.status, disp)
    out = rgb.copy()
    draw_box(out, box, color, thickness=max(3, h // 120))
    out = draw_caption(out, GUIDE_TEXT, w // 2, y2 + h // 40, font_path)
    banner = render_banner(overlay_text(smoothed, disp, font_path), color, w, font_path, max_height=h // 4)
    out[: banner.shape[0]] = banner
    return out, smoothed, history
