"""이미지 1장 예측: 클래스 확률, 양극 확률, 불확실 여부, latency(ms)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

from .model_loader import LoadedModel
from .preprocess import build_transform, to_tensor_batch

# 화면 표시용 판정 상태
POSITIVE = "positive"
NEGATIVE = "negative"
UNCERTAIN = "uncertain"


@dataclass
class Prediction:
    """예측 결과 한 건."""

    class_probs: dict[str, float]   # config의 class_names → 확률 (합 1)
    positive_prob: float            # 양극(+)일 확률
    status: str                     # POSITIVE | NEGATIVE | UNCERTAIN
    confidence: float               # 예측한 쪽 확률 (max)
    latency_ms: float               # 전처리 + 추론 시간


def status_from_prob(positive_prob: float, threshold: float) -> str:
    """양극 확률 → 판정. 더 큰 쪽의 확률이 임계값보다 낮으면 '불확실'."""
    confidence = max(positive_prob, 1.0 - positive_prob)
    if confidence < threshold:
        return UNCERTAIN
    return POSITIVE if positive_prob >= 0.5 else NEGATIVE


class Predictor:
    """앱 시작 시 한 번 만들어 두고 재사용하는 예측기."""

    def __init__(self, loaded: LoadedModel, cfg: dict[str, Any]) -> None:
        self.loaded = loaded
        self.model = loaded.model
        self.device = loaded.device
        self.class_names: list[str] = list(cfg["model"]["class_names"])
        self.num_outputs = int(cfg["model"]["num_outputs"])
        self.positive_index = self.class_names.index(cfg["model"]["positive_class"])
        self.threshold = float(cfg["inference"]["confidence_threshold"])
        self.transform = build_transform(cfg["preprocess"])
        # 노트북 GPU는 몇 초만 쉬어도 절전 상태가 되어 다음 추론이 1초 가까이 걸린다.
        # 이만큼 쉬었으면 측정 전에 짧게 다시 워밍업한다 (0이면 끔).
        self.rewarm_after_s = float(cfg["inference"].get("rewarm_after_idle_s", 0) or 0)
        self._last_call = time.perf_counter()
        self.model.eval()

    # -------------------------------------------------------------- 확률 계산
    def logits_to_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """(N, num_outputs) 로짓 → (N, 2) 확률. 열 순서는 class_names와 같다.

        출력 1개(sigmoid)는 BCE 학습 관례대로 'class_names[1]일 확률'로 해석한다.
        """
        if self.num_outputs == 1:
            p1 = torch.sigmoid(logits.reshape(-1))
            return torch.stack([1.0 - p1, p1], dim=1)
        return torch.softmax(logits, dim=1)

    # -------------------------------------------------------------- 예측
    @torch.inference_mode()
    def predict(self, img: Image.Image) -> Prediction:
        """RGB PIL 이미지 1장 → Prediction."""
        if self.rewarm_after_s and time.perf_counter() - self._last_call > self.rewarm_after_s:
            self._run_dummy(2)
        start = time.perf_counter()
        x = to_tensor_batch(img, self.transform).to(self.device)
        logits = self.model(x)
        probs = self.logits_to_probs(logits)[0].float().cpu()  # .cpu()가 GPU 동기화 역할도 한다
        latency_ms = (time.perf_counter() - start) * 1000.0
        self._last_call = time.perf_counter()

        class_probs = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        pos = float(probs[self.positive_index])
        return Prediction(
            class_probs=class_probs,
            positive_prob=pos,
            status=status_from_prob(pos, self.threshold),
            confidence=max(pos, 1.0 - pos),
            latency_ms=latency_ms,
        )

    def warmup(self, runs: int = 3) -> None:
        """첫 추론은 느리므로(cuDNN 초기화 등) 몇 번 미리 돌려 둔다."""
        self._run_dummy(runs)
        self._last_call = time.perf_counter()

    @torch.inference_mode()
    def _run_dummy(self, runs: int) -> None:
        """측정하지 않는 빈 추론 (워밍업용)."""
        # 실제 전처리를 거친 입력을 써야 config의 입력 크기와 맞는다
        x = to_tensor_batch(Image.new("RGB", (320, 320), (128, 128, 128)), self.transform).to(self.device)
        for _ in range(max(0, runs)):
            self.model(x).cpu()
