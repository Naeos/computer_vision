"""라벨 색/텍스트, 결과 카드 HTML, 프레임에 라벨 그리기."""

from __future__ import annotations

import html
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model_loader import LoadedModel
from .predictor import NEGATIVE, POSITIVE, UNCERTAIN, Prediction

# OS별 기본 한글 폰트 후보 (config의 display.font_path가 없을 때)
_FONT_CANDIDATES = {
    "win32": ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf"],
    "darwin": ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/Library/Fonts/AppleGothic.ttf"],
    "linux": [
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ],
}
# 한글 폰트를 못 찾았을 때 영상에 쓸 영문 라벨
_ASCII_LABELS = {POSITIVE: "POSITIVE (+)", NEGATIVE: "NEGATIVE (-)", UNCERTAIN: "UNCERTAIN"}


# ------------------------------------------------------------------ 라벨/색

def status_text(status: str, disp: dict[str, Any]) -> str:
    """판정 상태 → 화면 표시 문자열 (config display 항목)."""
    return {
        POSITIVE: disp["positive_label"],
        NEGATIVE: disp["negative_label"],
        UNCERTAIN: disp.get("uncertain_label", "불확실"),
    }[status]


def status_color(status: str, disp: dict[str, Any]) -> str:
    """판정 상태 → 색 (+ 빨강, − 파랑, 불확실 회색)."""
    return {
        POSITIVE: disp.get("positive_color", "#e03131"),
        NEGATIVE: disp.get("negative_color", "#1971c2"),
        UNCERTAIN: disp.get("uncertain_color", "#868e96"),
    }[status]


def label_dict(pred: Prediction, disp: dict[str, Any]) -> dict[str, float]:
    """gr.Label용 {표시 이름: 확률}. 두 클래스 확률 막대로 보인다."""
    return {disp["positive_label"]: pred.positive_prob, disp["negative_label"]: 1.0 - pred.positive_prob}


# ------------------------------------------------------------------ HTML

def result_card_html(pred: Prediction, disp: dict[str, Any], threshold: float) -> str:
    """큰 결과 카드. 판정 색 배경 + 확신도 + 추론 시간."""
    color = status_color(pred.status, disp)
    title = html.escape(status_text(pred.status, disp))
    if pred.status == UNCERTAIN:
        sub = f"확신도 {pred.confidence:.1%} &lt; 임계값 {threshold:.0%} — 각도·조명·거리를 바꿔 다시 찍어 보세요"
    else:
        sub = f"확신도 {pred.confidence:.1%}"
    return (
        f'<div class="result-card" style="background:{color}">'
        f'<div class="result-title">{title}</div>'
        f'<div class="result-sub">{sub}</div>'
        f'<div class="result-meta">추론 시간 {pred.latency_ms:.1f} ms</div>'
        "</div>"
    )


def placeholder_card_html(text: str = "결과가 여기에 표시됩니다") -> str:
    """입력 전 빈 카드."""
    return f'<div class="result-card result-empty"><div class="result-sub">{html.escape(text)}</div></div>'


def model_info_html(lm: LoadedModel) -> str:
    """상단 모델 정보 줄 (구조, 파라미터 수, 디바이스, 가중치 파일)."""
    device = str(lm.device).upper()
    weights = html.escape(Path(lm.weights_path).name) if lm.weights_path else "없음"
    return (
        '<div class="model-info">'
        f"<span><b>모델</b> {html.escape(lm.arch)}</span>"
        f"<span><b>파라미터</b> {lm.num_params / 1e6:.2f}M</span>"
        f"<span><b>디바이스</b> {device}</span>"
        f"<span><b>가중치</b> {weights}</span>"
        "</div>"
    )


def warning_banner_html(messages: list[str], is_error: bool = False) -> str:
    """더미 모드/로드 실패 경고 배너. 메시지가 없으면 빈 문자열."""
    if not messages:
        return ""
    cls = "banner banner-error" if is_error else "banner"
    body = "<br>".join(html.escape(m).replace("\n", "<br>") for m in messages)
    return f'<div class="{cls}">⚠ {body}</div>'


# ------------------------------------------------------------------ 프레임 오버레이

def find_korean_font(font_path: str | None = None) -> str | None:
    """설정한 폰트 → OS 기본 한글 폰트 순으로 찾는다. 없으면 None."""
    candidates = [font_path] if font_path else []
    key = "win32" if sys.platform.startswith("win") else ("darwin" if sys.platform == "darwin" else "linux")
    candidates += _FONT_CANDIDATES[key]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


@lru_cache(maxsize=16)
def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """폰트 객체 캐시 (프레임마다 다시 읽지 않도록)."""
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def render_banner(text: str, color_hex: str, width: int, font_path: str | None,
                  max_height: int | None = None) -> np.ndarray:
    """프레임 위쪽에 붙일 라벨 띠(RGB 배열)를 만든다. 예측이 바뀔 때만 새로 그리면 된다.

    max_height: 아주 납작한 영상에서 띠가 프레임보다 커지지 않도록 하는 상한.
    """
    height = max(36, int(width * 0.075))
    if max_height:
        height = max(8, min(height, int(max_height)))
    font = _load_font(font_path, int(height * 0.62))
    banner = Image.new("RGB", (width, height), _hex_to_rgb(color_hex))
    draw = ImageDraw.Draw(banner)
    _, top, _, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text((int(height * 0.3), (height - (bottom + top)) // 2), text, font=font, fill=(255, 255, 255))
    return np.asarray(banner)


def overlay_text(pred: Prediction, disp: dict[str, Any], font_path: str | None) -> str:
    """영상에 쓸 라벨 문자열. 한글 폰트가 없으면 영문으로."""
    name = status_text(pred.status, disp) if font_path else _ASCII_LABELS[pred.status]
    return f"{name}   {pred.positive_prob:.0%} (+)"


def draw_box(frame_rgb: np.ndarray, box: tuple[int, int, int, int], color_hex: str, thickness: int = 3) -> None:
    """프레임(RGB, 제자리 수정)에 사각형 테두리를 그린다."""
    x1, y1, x2, y2 = box
    c = _hex_to_rgb(color_hex)
    frame_rgb[y1:y1 + thickness, x1:x2] = c
    frame_rgb[max(y2 - thickness, 0):y2, x1:x2] = c
    frame_rgb[y1:y2, x1:x1 + thickness] = c
    frame_rgb[y1:y2, max(x2 - thickness, 0):x2] = c


def draw_caption(frame_rgb: np.ndarray, text: str, center_x: int, top_y: int, font_path: str | None) -> np.ndarray:
    """프레임에 반투명 검은 바탕의 안내 문구를 그린 새 배열을 돌려준다 (웹캠 가이드용)."""
    h, w = frame_rgb.shape[:2]
    font = _load_font(font_path, max(14, h // 26))
    img = Image.fromarray(frame_rgb).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x1, y1, x2, y2 = draw.textbbox((0, 0), text, font=font)
    tw, th = x2 - x1, y2 - y1
    pad = max(4, th // 3)
    left = int(min(max(center_x - tw // 2, pad), max(w - tw - pad, pad)))
    top = int(min(max(top_y, pad), max(h - th - pad, pad)))
    draw.rectangle([left - pad, top - pad, left + tw + pad, top + th + pad], fill=(0, 0, 0, 150))
    draw.text((left - x1, top - y1), text, font=font, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB")).copy()


def _hex_to_rgb(color_hex: str) -> tuple[int, int, int]:
    """'#e03131' → (224, 49, 49)."""
    h = color_hex.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ------------------------------------------------------------------ CSS

APP_CSS = """
.result-card { border-radius: 16px; padding: 28px 20px; text-align: center; color: #fff; min-height: 150px;
               display: flex; flex-direction: column; justify-content: center; gap: 6px; }
.result-empty { background: var(--block-background-fill); color: var(--body-text-color-subdued);
                border: 2px dashed var(--border-color-primary); }
.result-card:not(.result-empty) div { color: #fff !important; }   /* 테마 글자색보다 우선 */
.result-title { font-size: 2.6rem; font-weight: 800; line-height: 1.1; }
.result-sub   { font-size: 1.05rem; opacity: .95; }
.result-meta  { font-size: .9rem; opacity: .8; }
.model-info { display: flex; flex-wrap: wrap; gap: 8px 22px; font-size: .95rem; color: var(--body-text-color-subdued); }
.banner { background: #fff3bf; color: #5c3c00; border: 1px solid #fcc419; border-radius: 10px; padding: 10px 14px;
          font-weight: 600; }
.banner-error { background: #ffe3e3; color: #7d1a1a; border-color: #ff8787; }
.summary-table table { width: 100%; }
"""
