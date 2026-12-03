"""영상 판별: 프레임 샘플링 → 프레임별 예측 → 라벨을 입힌 결과 영상 / 구간 요약 / 그래프."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
from matplotlib import font_manager
from matplotlib.figure import Figure

from .config import resolve_path
from .predictor import NEGATIVE, POSITIVE, UNCERTAIN, Prediction, Predictor, status_from_prob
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
    positive_prob: float            # 이 프레임 하나의 양극 확률 (원래 값)
    status: str                     # 이 프레임 하나의 판정
    latency_ms: float
    smoothed_prob: float | None = None    # 최근 N프레임 이동평균 양극 확률 (smooth_at이 채움)
    smoothed_status: str | None = None    # 이동평균으로 낸 판정 — 구간 요약에 쓴다

    @property
    def segment_status(self) -> str:
        """구간 요약에 쓸 판정: 이동평균이 있으면 그것, 없으면 프레임 판정."""
        return self.smoothed_status or self.status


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
    smoothing_window: int = 1       # 구간 판정에 쓴 이동평균 프레임 수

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
        debug = DebugCropSaver.from_config(vcfg, out_path.stem)
        window = max(1, int(vcfg.get("smoothing_window", 1)))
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
                    box = box_src if center_crop else None
                    model_input = crop_frame(rgb, box)
                    pred = predictor.predict(Image.fromarray(model_input))
                    if debug:
                        debug.maybe_save(idx / fps, model_input, rgb, box, pred)
                    frames.append(FrameResult(idx / fps, pred.positive_prob, pred.status, pred.latency_ms))
                    # 라벨 띠는 이동평균 값으로 (구간 요약과 같은 값, 프레임마다 깜빡이지 않게)
                    shown = smooth_at(frames, len(frames) - 1, window, predictor.threshold)
                    banner = render_banner(overlay_text(shown, disp, font_path), status_color(shown.status, disp),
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
    # 각 프레임의 이동평균은 위 루프에서 이미 채웠다 (smooth_at)
    segments = build_segments(frames, processed_s, float(vcfg.get("min_segment_s", 0)))
    return VideoResult(out_path, frames, segments, processed_s, fps, rotation, truncated, notes, window)


def crop_frame(rgb: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    """모델에 넣을 영역. box가 없으면 프레임 전체."""
    if box is None:
        return rgb
    x1, y1, x2, y2 = box
    return np.ascontiguousarray(rgb[y1:y2, x1:x2])


class DebugCropSaver:
    """모델에 실제로 들어가는 이미지를 every_s초마다 저장한다 (크롭 위치 확인용).

    저장 파일 (영상마다 하위 폴더):
    - t003.0s_positive_p0.91_crop.png : predict()에 들어간 이미지 그대로 (Resize 전, 무손실)
    - t003.0s_positive_p0.91_frame.jpg: 회전 보정된 전체 프레임 + 크롭 박스(노란 선) 위치
    """

    def __init__(self, folder: Path, every_s: float) -> None:
        self.folder = folder
        self.every_s = every_s
        self._next_t = 0.0
        folder.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, vcfg: dict[str, Any], name: str) -> "DebugCropSaver | None":
        """config의 debug_crops_dir(output_dir 기준) / debug_crop_every_s로 만든다. 꺼져 있으면 None."""
        every_s = float(vcfg.get("debug_crop_every_s") or 0)
        folder = vcfg.get("debug_crops_dir")
        if every_s <= 0 or not folder:
            return None
        return cls(resolve_path(vcfg.get("output_dir", "outputs")) / folder / name, every_s)

    def maybe_save(self, t: float, model_input: np.ndarray, frame_rgb: np.ndarray,
                   box: tuple[int, int, int, int] | None, pred: Prediction) -> None:
        """다음 저장 시각이 지났으면 저장한다. 저장 실패는 판별을 멈추지 않는다."""
        if t + 1e-6 < self._next_t:
            return
        self._next_t = (math.floor(t / self.every_s + 1e-6) + 1) * self.every_s
        stem = f"t{t:05.1f}s_{pred.status}_p{pred.positive_prob:.2f}"
        try:
            Image.fromarray(model_input).save(self.folder / f"{stem}_crop.png")
            overview = frame_rgb.copy()
            if box is not None:
                draw_box(overview, box, "#ffd43b", thickness=max(2, overview.shape[0] // 200))
            img = Image.fromarray(overview)
            img.thumbnail((720, 720))
            img.save(self.folder / f"{stem}_frame.jpg", quality=85)
        except OSError:
            pass


# ------------------------------------------------------------------ 후처리

def smooth_frames(frames: list[FrameResult], window: int, threshold: float) -> None:
    """각 프레임에 '최근 window프레임(자기 포함) 평균' 양극 확률과 그 판정을 채운다 (제자리 수정).

    sample_fps 5, window 5 → 약 1초 평균. 앞부분은 있는 프레임만 평균낸다.
    한두 프레임만 튀는 예측(손이 지나감, 초점 흔들림)이 구간 판정을 뒤집지 않게 한다.
    """
    for i in range(len(frames)):
        smooth_at(frames, i, window, threshold)


def smooth_at(frames: list[FrameResult], i: int, window: int, threshold: float) -> Prediction:
    """frames[i]에 최근 window프레임(i 포함, 그 이전만) 평균과 판정을 채우고, 화면 표시용 Prediction으로 돌려준다.

    과거 프레임만 쓰므로 영상 처리 중(라벨 띠)에도, 끝난 뒤(구간 요약)에도 같은 값이 나온다.
    """
    window = max(1, int(window))
    recent = frames[max(0, i + 1 - window): i + 1]
    avg = float(np.mean([f.positive_prob for f in recent]))
    status = status_from_prob(avg, threshold)
    frames[i].smoothed_prob, frames[i].smoothed_status = avg, status
    return Prediction(class_probs={}, positive_prob=avg, status=status,
                      confidence=max(avg, 1.0 - avg), latency_ms=frames[i].latency_ms)


def build_segments(frames: list[FrameResult], end_s: float, min_segment_s: float = 0.0) -> list[Segment]:
    """연속으로 같은 판정이 나온 프레임을 묶어 구간으로 만든다.

    판정은 segment_status(이동평균 판정, 없으면 프레임 판정)를 쓴다.
    그래도 임계값 근처에서 흔들리면 짧은 조각 구간이 생기므로,
    min_segment_s보다 짧은 구간은 앞뒤 중 더 긴 이웃 구간에 합친다.
    (프레임별 원래 값은 그래프에 그대로 남는다.)
    """
    groups: list[tuple[str, list[FrameResult]]] = []
    for f in frames:
        if groups and groups[-1][0] == f.segment_status:
            groups[-1][1].append(f)
        else:
            groups.append((f.segment_status, [f]))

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
    if result.smoothing_window > 1:
        # 표 바로 아래 (빈 줄 다음)에 판정 기준 안내. 창 길이(초) = 프레임 수 × 샘플 간격
        dt = result.frames[1].time_s - result.frames[0].time_s if len(result.frames) > 1 else 0.0
        span = f"(약 {result.smoothing_window * dt:.1f}초) " if dt > 0 else ""
        lines.insert(len(result.segments) + 3,
                     f"_구간 판정은 최근 {result.smoothing_window}프레임 {span}이동평균 기준입니다 (그래프의 굵은 선)._\n")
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
    # 프레임별 원래 값: 옅은 선 + 판정 색 점
    ax.plot(t, p, color="#adb5bd", lw=1.0, zorder=2, label="프레임별 값")
    ax.scatter(t, p, c=[status_color(f.status, disp) for f in result.frames], s=14, alpha=0.7, zorder=3)
    # 구간 판정에 쓴 이동평균: 굵은 선
    if all(f.smoothed_prob is not None for f in result.frames):
        sp = [f.smoothed_prob for f in result.frames]
        ax.plot(t, sp, color="#212529", lw=2.2, zorder=4, label=f"이동평균 (최근 {result.smoothing_window}프레임)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=9)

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
