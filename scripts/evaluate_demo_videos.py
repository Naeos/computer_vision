"""즉석 촬영 영상 테스트: samples/videos 영상을 영상 판별 기능으로 돌려 정답과 비교 → docs/demo_test.md

- 웹앱 영상 탭과 같은 함수(process_video)와 같은 설정(config.yaml, "가운데 영역만 판별" 켬)을 쓴다.
- 정답이 "제외"인 구간(음극→양극 전환 중)의 프레임은 정확도 계산에서 뺀다.
- 맞은 프레임 비율 = 맞은 프레임 / 평가 프레임. 불확실 프레임은 틀린 것으로 세지 않고 따로 센다.

실행: python scripts/evaluate_demo_videos.py [--out docs/demo_test.md]
"""

from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.model_loader import load_model  # noqa: E402
from src.predictor import NEGATIVE, POSITIVE, UNCERTAIN, Predictor  # noqa: E402
from src.video import FrameResult, Segment, VideoResult, process_video  # noqa: E402

VIDEO_DIR = ROOT / "samples" / "videos"
END = float("inf")


@dataclass
class Truth:
    """영상 1개의 정답. spans: (시작초, 끝초, 정답 클래스 또는 None=평가 제외)."""

    file: str
    title: str
    spans: list[tuple[float, float, str | None]]
    note: str = ""
    # 비고용: 이 구간을 뺐을 때의 정확도도 따로 계산 (예: 박스를 벗어난 구간)
    note_exclude: list[tuple[float, float]] | None = None
    # 디버그 크롭(outputs/debug_crops)을 직접 보고 확인한 사항
    observed: str = ""


# 정답 (촬영자 확인, 2026-12-03)
TRUTHS = [
    Truth("건전지양극테스트.mp4", "양극", [(0, END, POSITIVE)],
          observed="0~3초는 크롭 안에 단자가 없이 바닥만 보였는데도 양극으로 판정 (정답과 우연히 일치)"),
    Truth("건전지음극양극테스트.mp4", "음극 → 양극",
          [(0, 5, NEGATIVE), (5, 6, None), (6, END, POSITIVE)],
          note="5~6초는 뒤집는 중이라 평가에서 제외",
          observed="1·4·5초 무렵은 크롭 안이 바닥·손뿐이었고 양극 쪽으로 기울어 틀림/불확실이 됨"),
    Truth("건전지음극테스트 .mp4", "음극 (카드 배경)", [(0, END, NEGATIVE)]),
    Truth("은색건전지음극테스트.mp4", "은색 음극 ①", [(0, END, NEGATIVE)]),
    Truth("은색건전지음극수정본테스트.mp4", "은색 음극 ②", [(0, END, NEGATIVE)],
          note="3~5초에 건전지가 가이드 박스를 벗어남, 8초부터 손으로 집어 듦",
          note_exclude=[(3, 5), (8, END)]),
]


# ------------------------------------------------------------------ 채점

def truth_at(t: float, spans: list[tuple[float, float, str | None]]) -> str | None:
    for start, end, label in spans:
        if start <= t < end:
            return label
    return None


@dataclass
class Score:
    total: int
    correct: int
    wrong: int
    uncertain: int

    @property
    def acc(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def acc_decided(self) -> float:
        decided = self.correct + self.wrong
        return self.correct / decided if decided else 0.0


def score(frames: list[FrameResult], spans, smoothed: bool, skip: list[tuple[float, float]] | None = None) -> Score:
    total = correct = wrong = unc = 0
    for f in frames:
        gt = truth_at(f.time_s, spans)
        if gt is None or (skip and any(a <= f.time_s < b for a, b in skip)):
            continue
        st = f.segment_status if smoothed else f.status
        total += 1
        if st == UNCERTAIN:
            unc += 1
        elif st == gt:
            correct += 1
        else:
            wrong += 1
    return Score(total, correct, wrong, unc)


# ------------------------------------------------------------------ 표 만들기

KO = {POSITIVE: "양극(+)", NEGATIVE: "음극(−)", UNCERTAIN: "불확실"}


def fmt_spans(spans, end_s: float) -> str:
    parts = []
    for a, b, label in spans:
        b = min(b, end_s)
        if a >= end_s:
            continue
        parts.append(f"{a:g}~{b:.1f}초 {KO[label] if label else '제외'}")
    return "<br>".join(parts)


def fmt_segments(segs: list[Segment]) -> str:
    return "<br>".join(f"{s.start_s:.1f}~{s.end_s:.1f}초 {KO[s.status]}" for s in segs)


def fmt_score(s: Score) -> str:
    return f"**{s.acc:.0%}** ({s.correct}/{s.total}) | {s.wrong} | {s.uncertain} | {s.acc_decided:.0%}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/demo_test.md")
    args = ap.parse_args()

    cfg = copy.deepcopy(load_config())
    cfg["video"]["debug_crop_every_s"] = 0
    lm = load_model(cfg)
    if lm.is_dummy:
        raise SystemExit("가중치 파일(weights/model.pth)이 없어 평가할 수 없습니다.")
    predictor = Predictor(lm, cfg)
    predictor.warmup(3)

    results: list[tuple[Truth, VideoResult]] = []
    for tr in TRUTHS:
        path = VIDEO_DIR / tr.file
        if not path.exists():
            raise SystemExit(f"영상이 없습니다: {path}")
        print(f"처리 중: {tr.file}", flush=True)
        results.append((tr, process_video(path, predictor, cfg, center_crop=True)))

    v, inf = cfg["video"], cfg["inference"]
    main_rows, smooth_rows, notes = [], [], []
    all_raw = Score(0, 0, 0, 0)
    all_sm = Score(0, 0, 0, 0)
    for i, (tr, r) in enumerate(results, 1):
        raw = score(r.frames, tr.spans, smoothed=False)
        sm = score(r.frames, tr.spans, smoothed=True)
        for agg, s in ((all_raw, raw), (all_sm, sm)):
            agg.total += s.total
            agg.correct += s.correct
            agg.wrong += s.wrong
            agg.uncertain += s.uncertain
        note = tr.note
        if tr.note_exclude:
            ex = score(r.frames, tr.spans, smoothed=False, skip=tr.note_exclude)
            note += f". 이 구간을 빼면 맞은 비율 {ex.acc:.0%} ({ex.correct}/{ex.total}), 틀림 {ex.wrong}, 불확실 {ex.uncertain}"
        if tr.observed:
            note = f"{note}<br>" if note else ""
            note += f"관찰: {tr.observed}"
        main_rows.append(
            f"| {i} | {tr.title}<br>`{tr.file.strip()}` | {r.processed_s:.1f}초 | {fmt_spans(tr.spans, r.processed_s)} | "
            f"{fmt_segments(r.segments)} | {fmt_score(raw)} | {note or '-'} |"
        )
        smooth_rows.append(f"| {i} | {tr.title} | {fmt_score(raw)} | {fmt_score(sm)} |")

    md = [
        "# 즉석 촬영 영상 테스트",
        "",
        f"측정일: {datetime.now():%Y-%m-%d} · 스크립트: [scripts/evaluate_demo_videos.py](../scripts/evaluate_demo_videos.py)",
        "",
        "처음 보는 건전지를 휴대폰으로 즉석 촬영한 세로 영상 5개를 웹앱의 **영상 판별** 기능으로 돌린 결과입니다.",
        "",
        "## 조건",
        "",
        f"- 모델: {lm.arch} (`weights/model.pth`), 디바이스: {lm.device}",
        f"- 영상 탭 기본 설정 그대로: 가운데 영역만 판별(짧은 변의 {cfg['crop']['center_ratio']:.0%}), 초당 {v['sample_fps']}프레임 판별, "
        f"불확실 임계값 {inf['confidence_threshold']:.2f}, 구간 판정은 최근 {v['smoothing_window']}프레임 이동평균, "
        f"{v['min_segment_s']}초 미만 구간 병합",
        "- **맞은 비율** = 맞은 프레임 / 평가 프레임. 불확실 프레임은 틀림으로 세지 않고 따로 적었습니다.",
        "- **확정 판정 중 정확도** = 맞음 / (맞음 + 틀림). 모델이 양극·음극 중 하나로 답한 프레임만 본 값입니다.",
        "- 정답이 \"제외\"인 구간의 프레임은 계산에서 뺐습니다.",
        "",
        "## 영상별 결과 (프레임별 판정 기준)",
        "",
        "| # | 영상 | 길이 | 정답 구간 | 예측 구간 (화면의 구간 요약) | 맞은 비율 | 틀림 | 불확실 | 확정 판정 중 정확도 | 비고 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *main_rows,
        f"| | **전체** | | | | {fmt_score(all_raw)} | |",
        "",
        "## 프레임별 판정 vs 이동평균 판정",
        "",
        "결과 영상의 라벨 띠와 구간 요약은 최근 5프레임 이동평균으로 판정합니다. 같은 프레임을 두 방식으로 채점한 비교입니다.",
        "",
        "| # | 영상 | 프레임별: 맞은 비율 | 틀림 | 불확실 | 확정 중 정확도 | 이동평균: 맞은 비율 | 틀림 | 불확실 | 확정 중 정확도 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *smooth_rows,
        f"| | **전체** | {fmt_score(all_raw)} | {fmt_score(all_sm)} |",
        "",
    ]
    out = ROOT / args.out
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
