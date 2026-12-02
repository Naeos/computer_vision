"""영상 판별: 프레임 샘플링 → 프레임별 예측 → 라벨을 입힌 결과 영상 / 구간 요약 / 그래프."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure

from .config import resolve_path
from .predictor import NEGATIVE, POSITIVE, UNCERTAIN, Prediction, Predictor
from .preprocess import center_square_box
from .ui_utils import draw_box, find_korean_font, overlay_text, render_banner, status_color, status_text

# 진행 상황 콜백: (0~1 진행률, 설명)
ProgressFn = Callable[[float, str], None]
_DEFAULT_FPS = 30.0


class VideoError(RuntimeError):
    """영상을 처리할 수 없을 때 (메시지는 한국어)."""


@dataclass
class FrameResult:
    """샘플링한 프레임 1장의 예측."""

    time_s: float
    positive_prob: float
    status: str
    latency_ms: float


@dataclass
class Segment:
    """같은 판정이 이어진 구간."""

    start_s: float
    end_s: float
    status: str
    mean_positive_prob: float


@dataclass
class VideoResult:
    """영상 1개 처리 결과."""

    output_path: Path
    frames: list[FrameResult]
    segments: list[Segment]
    processed_s: float
    source_fps: float
    rotation_deg: int
    truncated: bool
    notes: list[str] = field(default_factory=list)

    @property
    def avg_latency_ms(self) -> float:
        """프레임당 평균 추론 시간."""
        return float(np.mean([f.latency_ms for f in self.frames])) if self.frames else 0.0


# ------------------------------------------------------------------ 영상 열기

def open_video(path: str | Path) -> tuple[cv2.VideoCapture, float, int]:
    """영상을 열고 (capture, fps, 회전 각도)를 돌려준다.

    휴대폰 세로 영상은 회전 메타데이터만 있고 픽셀은 가로로 저장된 경우가 많다.
    OpenCV의 자동 회전(CAP_PROP_ORIENTATION_AUTO)을 켜서 화면에 보이는 방향으로 읽는다.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("영상 파일을 열 수 없습니다. mp4 / mov 형식인지 확인해 주세요.")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0 or fps > 240:
        fps = _DEFAULT_FPS
    return cap, float(fps), rotation


def output_size(width: int, height: int, max_height: int) -> tuple[int, int]:
    """결과 영상 크기: 높이를 max_height 이하로 줄이고, H.264를 위해 짝수로 맞춘다."""
    scale = min(1.0, max_height / height) if max_height else 1.0
    w = max(2, int(round(width * scale / 2)) * 2)
    h = max(2, int(round(height * scale / 2)) * 2)
    return w, h


# ------------------------------------------------------------------ 결과 영상 저장

class H264Writer:
    """브라우저에서 재생되는 H.264 mp4 저장기 (imageio-ffmpeg 사용, RGB 프레임 입력)."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float) -> None:
        import imageio_ffmpeg

        self.path = path
        self._gen = imageio_ffmpeg.write_frames(
            str(path),
            size,
            fps=fps,
            codec="libx264",
            pix_fmt_out="yuv420p",
            quality=None,
            macro_block_size=2,
            output_params=["-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"],
        )
        self._gen.send(None)

    def write(self, frame_rgb: np.ndarray) -> None:
        """RGB 프레임 1장 추가."""
        self._gen.send(np.ascontiguousarray(frame_rgb))

    def close(self) -> None:
        """파일 마무리."""
        self._gen.close()


# ------------------------------------------------------------------ 메인 처리

def process_video(
    path: str | Path,
    predictor: Predictor,
    cfg: dict[str, Any],
    center_crop: bool = False,
    progress: ProgressFn | None = None,
) -> VideoResult:
    """영상을 처리해 결과 영상과 프레임별 예측을 만든다.

    - sample_fps에 맞춰 일정 간격의 프레임만 예측 (예: 30fps, sample_fps 5 → 6프레임마다 1장)
    - 예측하지 않은 프레임에는 직전 예측 라벨을 그대로 그린다
    - max_seconds를 넘는 부분은 처리하지 않는다
    """
    vcfg, disp = cfg["video"], cfg["display"]
    crop_ratio = float(cfg.get("crop", {}).get("center_ratio", 0.6))
    font_path = find_korean_font(disp.get("font_path"))

    cap, fps, rotation = open_video(path)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError("영상에서 프레임을 읽지 못했습니다. 빈 영상이거나 손상된 파일입니다.")

        src_h, src_w = frame.shape[:2]
        out_w, out_h = output_size(src_w, src_h, int(vcfg.get("max_output_height", 720)))
        step = max(1, int(round(fps / float(vcfg["sample_fps"]))))
        max_frames = int(float(vcfg.get("max_seconds", 30)) * fps)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        expected = min(total, max_frames) if total > 0 else max_frames

        out_dir = resolve_path(vcfg.get("output_dir", "outputs"))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"result_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.mp4"

        frames: list[FrameResult] = []
        banner: np.ndarray | None = None
        box_src = center_square_box(src_w, src_h, crop_ratio)
        box_out = center_square_box(out_w, out_h, crop_ratio)
        writer = H264Writer(out_path, (out_w, out_h), fps)
        idx = 0
        truncated = False
        try:
            while ok and frame is not None:
                if idx >= max_frames:
                    truncated = True
                    break
                if frame.shape[:2] != (src_h, src_w):  # 드물게 중간에 해상도가 바뀌는 영상 대비
                    frame = cv2.resize(frame, (src_w, src_h))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV는 BGR → 모델은 RGB

                if idx % step == 0:
                    pred = _predict_frame(predictor, rgb, box_src if center_crop else None)
                    frames.append(FrameResult(idx / fps, pred.positive_prob, pred.status, pred.latency_ms))
                    banner = render_banner(overlay_text(pred, disp, font_path), status_color(pred.status, disp),
                                           out_w, font_path, max_height=out_h // 4)

                out = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA) if (out_w, out_h) != (src_w, src_h) else rgb
                if center_crop:
                    draw_box(out, box_out, disp.get("crop_box_color", "#ffd43b"), thickness=max(2, out_h // 240))
                if banner is not None:
                    out[: banner.shape[0]] = banner
                writer.write(out)

                idx += 1
                if progress and idx % 10 == 0:
                    progress(min(idx / max(expected, 1), 1.0), f"프레임 {idx}/{expected} 처리 중")
                ok, frame = cap.read()
        finally:
            writer.close()
    finally:
        cap.release()

    if not frames:
        raise VideoError("예측할 프레임이 없습니다. 영상이 너무 짧거나 손상되었습니다.")

    processed_s = idx / fps
    notes = []
    if truncated:
        notes.append(f"영상이 {vcfg.get('max_seconds', 30)}초보다 길어 앞부분 {processed_s:.1f}초만 처리했습니다.")
    return VideoResult(out_path, frames, build_segments(frames, processed_s, float(vcfg.get("min_segment_s", 0))), processed_s, fps, rotation,
                       truncated, notes)


def _predict_frame(predictor: Predictor, rgb: np.ndarray, box: tuple[int, int, int, int] | None) -> Prediction:
    """RGB 프레임(필요하면 가운데만 잘라서) 예측."""
    from PIL import Image

    if box is not None:
        x1, y1, x2, y2 = box
        rgb = rgb[y1:y2, x1:x2]
    return predictor.predict(Image.fromarray(rgb))


# ------------------------------------------------------------------ 후처리

def build_segments(frames: list[FrameResult], end_s: float, min_segment_s: float = 0.0) -> list[Segment]:
    """연속으로 같은 판정이 나온 프레임을 묶어 구간으로 만든다.

    확률이 임계값 근처에서 흔들리면 0.2초짜리 조각 구간이 많이 생긴다.
    min_segment_s보다 짧은 구간은 더 긴 이웃 구간에 흡수시켜 요약 표를 읽기 쉽게 한다.
    (프레임별 원래 판정은 그래프에 그대로 남는다.)
    """
    groups: list[tuple[str, list[FrameResult]]] = []
    for f in frames:
        if groups and groups[-1][0] == f.status:
            groups[-1][1].append(f)
        else:
            groups.append((f.status, [f]))

    def duration(i: int) -> float:
        nxt = groups[i + 1][1][0].time_s if i + 1 < len(groups) else max(end_s, groups[i][1][-1].time_s)
        return nxt - groups[i][1][0].time_s

    while len(groups) > 1 and min_segment_s > 0:
        short = [i for i in range(len(groups)) if duration(i) < min_segment_s]
        if not short:
            break
        i = min(short, key=duration)
        # 더 긴 이웃 쪽으로 흡수 (판정은 이웃 것을 따른다)
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            j = i - 1 if duration(i - 1) >= duration(i + 1) else i + 1
        lo, hi = min(i, j), max(i, j)
        groups[lo:hi + 1] = [(groups[j][0], groups[lo][1] + groups[hi][1])]
        # 흡수 후 같은 판정끼리 붙어 있으면 합친다
        k = 0
        while k + 1 < len(groups):
            if groups[k][0] == groups[k + 1][0]:
                groups[k:k + 2] = [(groups[k][0], groups[k][1] + groups[k + 1][1])]
            else:
                k += 1

    segments: list[Segment] = []
    for i, (status, group) in enumerate(groups):
        seg_end = groups[i + 1][1][0].time_s if i + 1 < len(groups) else max(end_s, group[-1].time_s)
        segments.append(Segment(group[0].time_s, seg_end, status, float(np.mean([g.positive_prob for g in group]))))
    return segments


def summary_markdown(result: VideoResult, disp: dict[str, Any]) -> str:
    """구간별 결과 표 + 처리 정보 (gr.Markdown용)."""
    lines = ["| 구간 | 판정 | 평균 양극 확률 |", "|---|---|---|"]
    for s in result.segments:
        lines.append(f"| {s.start_s:.1f} ~ {s.end_s:.1f}초 | **{status_text(s.status, disp)}** | {s.mean_positive_prob:.1%} |")

    counts = {st: sum(1 for f in result.frames if f.status == st) for st in (POSITIVE, NEGATIVE, UNCERTAIN)}
    lines += [
        "",
        f"- 처리 길이: **{result.processed_s:.1f}초** (원본 {result.source_fps:.1f}fps"
        + (", 회전 정보에 맞춰 방향 보정" if result.rotation_deg else "") + ")",
        f"- 예측한 프레임: {len(result.frames)}장 — "
        f"{status_text(POSITIVE, disp)} {counts[POSITIVE]} / {status_text(NEGATIVE, disp)} {counts[NEGATIVE]}"
        f" / {status_text(UNCERTAIN, disp)} {counts[UNCERTAIN]}",
        f"- 프레임당 평균 추론 시간: **{result.avg_latency_ms:.1f} ms**",
    ]
    for note in result.notes:
        lines.append(f"- ⚠ {note}")
    return "\n".join(lines)


def timeline_figure(result: VideoResult, disp: dict[str, Any], threshold: float) -> Figure:
    """시간대별 양극 확률 그래프. 임계값 위는 빨강(+), 아래는 파랑(−) 배경."""
    _use_korean_font(disp.get("font_path"))
    fig = Figure(figsize=(8, 3.2), dpi=100)
    ax = fig.add_subplot(111)
    t = [f.time_s for f in result.frames]
    p = [f.positive_prob for f in result.frames]

    ax.axhspan(threshold, 1.0, color=disp.get("positive_color", "#e03131"), alpha=0.08, lw=0)
    ax.axhspan(0.0, 1.0 - threshold, color=disp.get("negative_color", "#1971c2"), alpha=0.08, lw=0)
    ax.axhline(0.5, color="#adb5bd", lw=1, ls="--")
    ax.plot(t, p, color="#343a40", lw=1.6, zorder=2)
    ax.scatter(t, p, c=[status_color(f.status, disp) for f in result.frames], s=18, zorder=3)

    ax.set_xlim(0, max(result.processed_s, 0.1))
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("시간 (초)")
    ax.set_ylabel("양극(+) 확률")
    ax.set_yticks([0, 1 - threshold, 0.5, threshold, 1])
    ax.grid(axis="x", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def _use_korean_font(font_path: str | None) -> None:
    """matplotlib에서 한글이 네모로 깨지지 않게 폰트를 등록한다."""
    import matplotlib

    path = find_korean_font(font_path)
    if path:
        font_manager.fontManager.addfont(path)
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
    matplotlib.rcParams["axes.unicode_minus"] = False
