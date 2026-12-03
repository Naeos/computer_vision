"""영상 구간 요약: 이동평균 판정 + 짧은 구간 병합, 그래프에 원래 값과 이동평균을 같이 그리는지."""

from __future__ import annotations

import pytest

from src.config import load_config
from src.predictor import NEGATIVE, POSITIVE, UNCERTAIN, status_from_prob
from src.video import FrameResult, VideoResult, build_segments, smooth_frames, summary_markdown, timeline_figure

THR = 0.70
DT = 0.2  # sample_fps 5


def frames_from(probs: list[float]) -> list[FrameResult]:
    return [FrameResult(i * DT, p, status_from_prob(p, THR), 1.0) for i, p in enumerate(probs)]


def test_config_values():
    v = load_config()["video"]
    assert v["smoothing_window"] == 5
    assert v["min_segment_s"] == 0.5


def test_smooth_frames_is_trailing_mean():
    fr = frames_from([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    smooth_frames(fr, 5, THR)
    # 앞부분은 있는 프레임만 평균
    assert [f.smoothed_prob for f in fr[:3]] == pytest.approx([1.0, 0.5, 2 / 3])
    # 이후는 최근 5개 (자기 포함)
    assert fr[4].smoothed_prob == pytest.approx(0.6)        # 1,0,1,0,1
    assert fr[6].smoothed_prob == pytest.approx(0.8)        # 1,0,1,1,1
    assert fr[6].smoothed_status == POSITIVE
    # 원래 프레임 값은 그대로 남는다
    assert [f.positive_prob for f in fr] == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]


def test_single_outlier_frame_does_not_flip_segment():
    """음극 구간 중간에 한 프레임만 양극으로 튀어도 구간은 음극 하나로 나온다."""
    fr = frames_from([0.05] * 10 + [0.95] + [0.05] * 10)
    assert sum(f.status == POSITIVE for f in fr) == 1       # 프레임 판정은 튐
    smooth_frames(fr, 5, THR)
    segs = build_segments(fr, len(fr) * DT, 0.5)
    assert [s.status for s in segs] == [NEGATIVE]


def test_real_flip_is_detected_with_about_half_second_lag():
    """음극 → 양극으로 실제로 돌리면 구간이 바뀐다. 이동평균이라 경계는 약간 늦게 잡힌다."""
    fr = frames_from([0.05] * 15 + [0.95] * 15)             # 3.0초에 뒤집음
    smooth_frames(fr, 5, THR)
    segs = build_segments(fr, len(fr) * DT, 0.5)
    assert [s.status for s in segs] == [NEGATIVE, POSITIVE]
    assert 3.0 <= segs[1].start_s <= 3.0 + 4 * DT          # 최대 4프레임(0.8초) 늦음
    assert segs[-1].end_s == pytest.approx(6.0)


def test_short_segment_merged_into_neighbor_under_half_second():
    """0.4초(2프레임) 구간은 합쳐지고, 0.6초(3프레임) 구간은 남는다."""
    def statuses(seq):
        fr = [FrameResult(i * DT, 0.5, s, 1.0) for i, s in enumerate(seq)]
        return [s.status for s in build_segments(fr, len(fr) * DT, 0.5)]

    assert statuses([POSITIVE] * 8 + [UNCERTAIN] * 2 + [POSITIVE] * 8) == [POSITIVE]
    assert statuses([POSITIVE] * 8 + [UNCERTAIN] * 3 + [POSITIVE] * 8) == [POSITIVE, UNCERTAIN, POSITIVE]


def test_segments_use_smoothed_status_and_cover_whole_video():
    fr = frames_from([0.05] * 10 + [0.5, 0.9, 0.3] + [0.95] * 12)
    smooth_frames(fr, 5, THR)
    segs = build_segments(fr, len(fr) * DT, 0.5)
    assert segs[0].start_s == 0.0 and segs[-1].end_s == pytest.approx(len(fr) * DT)
    for a, b in zip(segs, segs[1:]):
        assert a.end_s == pytest.approx(b.start_s)          # 빈틈 없이 이어짐
        assert a.status != b.status


def test_graph_shows_raw_and_smoothed(tmp_path):
    cfg = load_config()
    fr = frames_from([0.05] * 10 + [0.95] + [0.05] * 5 + [0.95] * 10)
    smooth_frames(fr, 5, THR)
    r = VideoResult(tmp_path / "x.mp4", fr, build_segments(fr, len(fr) * DT, 0.5), len(fr) * DT, 30.0, 0, False,
                    smoothing_window=5)
    ax = timeline_figure(r, cfg["display"], THR).axes[0]
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    assert list(lines["프레임별 값"].get_ydata()) == [f.positive_prob for f in fr]
    assert list(lines["이동평균 (최근 5프레임)"].get_ydata()) == pytest.approx([f.smoothed_prob for f in fr])
    assert "이동평균" in summary_markdown(r, cfg["display"])


# ------------------------------------------------------------------ 결과 영상 라벨 띠

class _AlternatingPredictor:
    """양극 0.95 / 음극 0.05를 번갈아 내는 가짜 예측기 (프레임마다 판정이 뒤집힘)."""

    threshold = THR

    def __init__(self) -> None:
        self.n = 0

    def predict(self, img):
        from src.predictor import Prediction

        p = 0.95 if self.n % 2 == 0 else 0.05
        self.n += 1
        return Prediction({"negative": 1 - p, "positive": p}, p, status_from_prob(p, THR), max(p, 1 - p), 1.0)


def test_banner_uses_moving_average(tmp_path, monkeypatch):
    """라벨 띠는 프레임 판정이 아니라 이동평균 값을 보여 주고, 구간 요약과 같은 값이다."""
    import copy

    import imageio_ffmpeg
    import numpy as np

    import src.video as video

    shown = []
    real_overlay = video.overlay_text
    monkeypatch.setattr(video, "overlay_text", lambda pred, disp, fp: shown.append(pred) or real_overlay(pred, disp, fp))

    cfg = copy.deepcopy(load_config())
    cfg["video"].update(output_dir=str(tmp_path), debug_crop_every_s=0, sample_fps=5, smoothing_window=5)
    path = tmp_path / "v.mp4"
    gen = imageio_ffmpeg.write_frames(str(path), (64, 48), fps=10, codec="libx264", macro_block_size=2)
    gen.send(None)
    for _ in range(30):
        gen.send(np.zeros((48, 64, 3), np.uint8))
    gen.close()

    r = video.process_video(path, _AlternatingPredictor(), cfg, center_crop=True)
    assert [f.status for f in r.frames].count(POSITIVE) >= 7          # 프레임 판정은 매번 뒤집힘
    assert len(shown) == len(r.frames)
    assert [s.positive_prob for s in shown] == pytest.approx([f.smoothed_prob for f in r.frames])
    assert all(s.status == UNCERTAIN for s in shown[1:])               # 평균 ≈ 0.5 → 띠는 계속 '불확실'
    assert [s.status for s in r.segments][-1] == UNCERTAIN
