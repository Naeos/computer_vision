"""팀원 모델(weights/model.pth) 연동 검증.

1. config.yaml이 팀원의 model_info.json과 같은 값을 쓰는지
2. 우리 전처리가 팀원 inference.py의 전처리와 픽셀 단위로 같은 텐서를 만드는지
3. samples/ 8장의 예측이 팀원이 보낸 sample_predictions.csv와 같은지 (가장 중요)

가중치 파일이 없으면(저장소를 막 clone한 경우) 3번은 건너뛴다.
가중치를 제대로 받았는지 확인할 때는 건너뛰지 말고 실패하도록 REQUIRE_WEIGHTS=1을 켠다.
    PowerShell: $env:REQUIRE_WEIGHTS=1; pytest tests/test_samples.py
"""

from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.model_loader import load_model
from src.predictor import Predictor
from src.preprocess import build_transform, load_image

SAMPLES_DIR = PROJECT_ROOT / "samples"
CSV_PATH = SAMPLES_DIR / "sample_predictions.csv"

# CSV는 소수 4자리로 반올림되어 있고(±5e-5), 학습 환경(Colab T4)과 이 PC의 연산 차이도 있어 약간의 오차를 허용한다
# (실측 최대 차이: CPU 4.5e-5, RTX 3050 GPU 1.3e-4)
PROB_TOL = 5e-4


def _read_csv() -> list[dict[str, str]]:
    with open(CSV_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


ROWS = _read_csv()
CFG = load_config()
WEIGHTS = resolve_path(CFG["model"]["weights"])
INFO_PATH = resolve_path(CFG["model"].get("info", "weights/model_info.json"))
REQUIRE_WEIGHTS = os.environ.get("REQUIRE_WEIGHTS") == "1"
needs_weights = pytest.mark.skipif(not WEIGHTS.exists() and not REQUIRE_WEIGHTS, reason=f"가중치 파일 없음: {WEIGHTS}")


def _reference_transform(info: dict) -> transforms.Compose:
    """reference/inference.py의 preprocess를 그대로 옮긴 것 (비교 기준)."""
    size = info["input_size"][-1]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(0.5, 0.5),
    ])


@pytest.fixture(scope="module")
def info() -> dict:
    return json.loads(INFO_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 1. 설정 일치

def test_config_matches_model_info(info: dict):
    m, p = CFG["model"], CFG["preprocess"]
    assert m["arch"] == info["arch"]
    assert m["num_outputs"] == info["num_classes"] == 2
    assert m["class_names"] == [info["idx_to_class"][str(i)] for i in range(info["num_classes"])]
    assert list(p["resize"]) == info["preprocess"]["resize"]
    assert not p.get("center_crop")
    assert list(p["mean"]) == info["preprocess"]["normalize_mean"]
    assert list(p["std"]) == info["preprocess"]["normalize_std"]


def test_csv_lists_all_sample_images():
    jpgs = sorted(p.name for p in SAMPLES_DIR.glob("*.jpg"))
    assert sorted(r["file"] for r in ROWS) == jpgs
    assert len(ROWS) == 8


# ------------------------------------------------------------------ 2. 전처리 일치

@pytest.mark.parametrize("row", ROWS, ids=[r["file"] for r in ROWS])
def test_preprocess_identical_to_reference(row: dict, info: dict):
    img = load_image(SAMPLES_DIR / row["file"])  # EXIF 회전 + RGB 변환 (inference.py와 같은 순서)
    ours = build_transform(CFG["preprocess"])(img)
    ref = _reference_transform(info)(img)
    assert ours.shape == (3, 224, 224)
    assert torch.equal(ours, ref)


def test_preprocess_identical_for_phone_photo(tmp_path: Path, info: dict):
    """샘플은 이미 224x224라 리사이즈가 사실상 일어나지 않는다.
    휴대폰 사진처럼 큰 비정사각형 + EXIF 회전 사진에서도 같은 텐서가 나오는지 따로 확인한다."""
    import numpy as np

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (900, 1600, 3), dtype=np.uint8))
    exif = img.getexif()
    exif[0x0112] = 6  # 90° 회전 필요
    img.save(tmp_path / "phone.jpg", exif=exif)

    loaded = load_image(tmp_path / "phone.jpg")
    assert loaded.size == (900, 1600)  # 회전이 적용되어 세로 사진이 됨
    ours = build_transform(CFG["preprocess"])(loaded)
    ref = _reference_transform(info)(loaded)
    assert ours.shape == (3, 224, 224)  # 짧은 변 기준 Resize(224)였다면 (3, 398, 224)가 된다
    assert torch.equal(ours, ref)


# ------------------------------------------------------------------ 3. 예측 일치

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", params=DEVICES)
def predictor(request) -> Predictor:
    if not WEIGHTS.exists():
        if REQUIRE_WEIGHTS:
            pytest.fail(f"가중치 파일이 없습니다: {WEIGHTS} — Release에서 받은 model.pth를 이 위치에 두세요.")
        pytest.skip(f"가중치 파일 없음: {WEIGHTS}")
    cfg = copy.deepcopy(CFG)
    cfg["inference"]["device"] = request.param
    cfg["inference"]["rewarm_after_idle_s"] = 0
    lm = load_model(cfg)
    assert not lm.is_dummy and lm.arch == "resnet34"
    return Predictor(lm, cfg)


@needs_weights
@pytest.mark.parametrize("row", ROWS, ids=[r["file"] for r in ROWS])
def test_sample_prediction_matches_teammate(row: dict, predictor: Predictor):
    pred = predictor.predict(load_image(SAMPLES_DIR / row["file"]))
    predicted = max(pred.class_probs, key=pred.class_probs.get)

    assert predicted == row["pred"], f"{row['file']}: 팀원 {row['pred']} ↔ 웹앱 {predicted}"
    assert pred.class_probs["negative"] == pytest.approx(float(row["prob_negative"]), abs=PROB_TOL)
    assert pred.class_probs["positive"] == pytest.approx(float(row["prob_positive"]), abs=PROB_TOL)
    assert pred.confidence == pytest.approx(float(row["confidence"]), abs=PROB_TOL)
