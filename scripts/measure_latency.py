"""웹앱 이미지 1장 처리 시간 측정 → docs/app_latency.md

측정 방법
- 전처리 포함: PIL 이미지 → Resize(224)·ToTensor·Normalize → 디바이스로 복사 → ResNet34 → Softmax → CPU로 결과 회수
  (웹앱 화면의 "추론 시간"과 같은 구간. Predictor.predict와 같은 순서)
- 전처리 제외: 이미 디바이스에 올라간 (1, 3, 224, 224) 텐서 → ResNet34 → Softmax → 결과 회수
- 각 조건마다 워밍업 5회 후 30회를 재서 평균을 낸다. GPU는 결과를 CPU로 가져오는 시점까지 재므로 비동기 실행이 끝난 시간이다.
- 파일 디코딩(jpg 읽기)과 EXIF 회전 보정은 두 경우 모두 제외한다 (영상 탭은 이미 메모리에 있는 프레임을 쓰므로).

실행: python scripts/measure_latency.py [--warmup 5] [--runs 30] [--out docs/app_latency.md]
"""

from __future__ import annotations

import argparse
import copy
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path  # noqa: E402
from src.model_loader import load_model  # noqa: E402
from src.preprocess import build_transform, center_square_box, load_image  # noqa: E402

SAMPLE_IMAGE = ROOT / "samples" / "20261125_230229.jpg"
SAMPLE_VIDEO_DIR = ROOT / "samples" / "videos"


# ------------------------------------------------------------------ 환경 정보

def cpu_name() -> str:
    """CPU 이름 (Windows는 WMI, 그 외는 platform 값)."""
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            if out:
                return " ".join(out.split())
        except (OSError, subprocess.SubprocessError):
            pass
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def devices() -> list[str]:
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ------------------------------------------------------------------ 측정

def time_ms(fn: Callable[[], None], warmup: int, runs: int) -> list[float]:
    """warmup회 버리고 runs회 측정한 시간(ms) 목록."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def video_crop_image() -> tuple[Image.Image, str] | None:
    """samples/videos 첫 영상의 첫 프레임에서 영상 탭과 같은 가운데 크롭을 만든다."""
    videos = sorted(SAMPLE_VIDEO_DIR.glob("*.mp4")) if SAMPLE_VIDEO_DIR.exists() else []
    if not videos:
        return None
    from src.video import open_video

    import cv2

    cap, _, _ = open_video(videos[0])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    cfg = load_config()
    x1, y1, x2, y2 = center_square_box(w, h, float(cfg["crop"]["center_ratio"]))
    rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb), f"영상 탭 크롭 {x2 - x1}×{y2 - y1} (원본 프레임 {w}×{h})"


def measure(device: str, img: Image.Image, warmup: int, runs: int) -> dict[str, list[float]]:
    cfg = copy.deepcopy(load_config())
    cfg["inference"]["device"] = device
    lm = load_model(cfg)
    if lm.is_dummy:
        raise SystemExit(f"가중치 파일이 없습니다: {resolve_path(cfg['model']['weights'])}")
    model, dev = lm.model.eval(), lm.device
    transform = build_transform(cfg["preprocess"])

    @torch.inference_mode()
    def with_pre() -> None:
        x = transform(img).unsqueeze(0).to(dev)
        torch.softmax(model(x), dim=1).cpu()

    x_ready = transform(img).unsqueeze(0).to(dev)

    @torch.inference_mode()
    def without_pre() -> None:
        torch.softmax(model(x_ready), dim=1).cpu()

    return {"포함": time_ms(with_pre, warmup, runs), "제외": time_ms(without_pre, warmup, runs)}


# ------------------------------------------------------------------ 보고서

def fmt(times: list[float]) -> str:
    return f"**{statistics.mean(times):.1f}** | {statistics.stdev(times):.1f} | {statistics.median(times):.1f} | {min(times):.1f} | {max(times):.1f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out", default="docs/app_latency.md")
    args = ap.parse_args()

    inputs = [(load_image(SAMPLE_IMAGE), f"샘플 이미지 {SAMPLE_IMAGE.name} (224×224)")]
    crop = video_crop_image()
    if crop:
        inputs.append(crop)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음"
    rows = []
    for dev in devices():
        for img, desc in inputs:
            print(f"측정 중: {dev} / {desc}", flush=True)
            res = measure(dev, img, args.warmup, args.runs)
            dev_name = "CPU" if dev == "cpu" else "GPU (CUDA)"
            rows.append(f"| {dev_name} | {desc} | 포함 | {fmt(res['포함'])} |")
            rows.append(f"| {dev_name} | {desc} | 제외 | {fmt(res['제외'])} |")

    md = [
        "# 웹앱 처리 속도 (이미지 1장)",
        "",
        f"측정일: {datetime.now():%Y-%m-%d %H:%M} · 스크립트: [scripts/measure_latency.py](../scripts/measure_latency.py)",
        "",
        "## 측정 환경",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| CPU | {cpu_name()} |",
        f"| GPU | {gpu} |",
        f"| OS | {platform.system()} {platform.release()} ({platform.version()}) |",
        f"| Python / PyTorch | {platform.python_version()} / {torch.__version__} |",
        f"| CPU 스레드 (torch) | {torch.get_num_threads()} |",
        f"| 모델 | ResNet34 파인튜닝, 입력 1×3×224×224, 배치 1 |",
        "",
        "## 측정 방법",
        "",
        f"- 조건마다 **워밍업 {args.warmup}회** 뒤 **{args.runs}회** 측정, 단위 ms.",
        "- **전처리 포함**: PIL 이미지 → `Resize((224,224))` · `ToTensor` · `Normalize(0.5, 0.5)` → 디바이스 복사 → ResNet34 → Softmax → 결과를 CPU로 회수. 웹앱 화면의 \"추론 시간\"과 같은 구간입니다.",
        "- **전처리 제외**: 이미 디바이스에 올려 둔 텐서로 ResNet34 → Softmax → 결과 회수만.",
        "- jpg 파일 디코딩과 EXIF 회전 보정은 두 경우 모두 빼고 쟀습니다.",
        "- 영상 탭 크롭은 휴대폰 세로 영상(1080×1920) 가운데를 잘라낸 648×648 이미지라 Resize 비용이 224×224 샘플보다 큽니다.",
        "",
        "## 결과",
        "",
        "| 디바이스 | 입력 | 전처리 | 평균 | 표준편차 | 중앙값 | 최소 | 최대 |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "웹앱은 `config.yaml`의 `device: auto` 설정으로 GPU가 있으면 GPU를 씁니다.",
        "노트북 GPU는 몇 초 쉬면 절전 상태가 되어 첫 요청이 느려지므로, 앱은 3초 이상 쉰 뒤 들어온 요청 전에 짧게 다시 워밍업합니다 (`rewarm_after_idle_s`).",
        "",
    ]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
