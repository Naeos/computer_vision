# 🔋 건전지 극성(+/−) 판별 웹앱

> 건전지 단면 사진·영상을 넣으면 **양극(+)** 인지 **음극(−)** 인지 딥러닝 모델(ResNet / VGG)이 판별해 주는 로컬 웹앱
> 2026 컴퓨터비전응용 팀 프로젝트 · 1조

![이미지 판별 화면](docs/02_image_tab.png)

> ⚠ 현재 스크린샷은 **더미 모델 + 합성 테스트 입력**으로 찍은 화면입니다. 학습된 가중치를 연결한 뒤 실제 건전지 사진으로 다시 찍어 교체할 예정입니다.

---

## 1. 주요 기능

| 탭 | 입력 | 출력 |
|---|---|---|
| 📷 **이미지 판별** | 사진 업로드 / 웹캠 스냅샷 / 붙여넣기 | 결과 카드(**양극 빨강 · 음극 파랑 · 불확실 회색**), 클래스별 확률 막대, 추론 시간 |
| 🎬 **영상 판별** (데모 주력) | 휴대폰으로 즉석 촬영한 mp4 / mov | 라벨을 입힌 결과 영상, 시간대별 양극 확률 그래프, 구간별 판정 표 |
| 🎥 **실시간 웹캠** | 노트북 웹캠 스트리밍 | 가이드 박스 안만 판별, 최근 5프레임 이동 평균으로 깜빡임 없이 표시 |

- 확신도가 임계값(기본 70%)보다 낮으면 억지로 맞히지 않고 **"불확실"** 로 표시합니다.
- 휴대폰 사진의 EXIF 회전, 세로 영상의 회전 메타데이터를 자동으로 보정합니다.
- 건전지가 화면에서 작게 찍혔을 때를 위해 **"가운데 영역만 판별"** 옵션이 있습니다.
- 30초보다 긴 영상은 앞 30초만 처리하고 안내 문구를 띄웁니다.
- 잘못된 파일, 빈 영상, 가중치 파일 없음 같은 오류가 나도 앱이 죽지 않고 한국어 메시지를 보여 줍니다.

| 영상 판별 | 실시간 웹캠 |
|---|---|
| ![영상 판별](docs/03_video_tab.png) | ![웹캠](docs/04_webcam_tab.png) |

---

## 2. 데이터셋

| 항목 | 내용 |
|---|---|
| 수집 방법 | 팀원이 건전지 단면(양극/음극)을 직접 촬영 |
| 원본 | 약 440장 |
| 증강 | 회전(0° / 90° / 180° / 270°) → 1,760장 |
| 클래스 | 2개 — 양극(+), 음극(−) |

---

## 3. 모델과 실험

VGG / ResNet × 전이학습(특징 추출) / 파인튜닝 × 데이터 증강 유무를 비교해 최종 모델을 골랐습니다.
선정 기준은 정확도, 파라미터 수, MACs, 모델 크기, 추론 시간(latency)입니다.

> TODO: 모델 담당 팀원의 실험 결과를 받으면 아래 표와 최종 선정 모델을 채운다.

| 모델 | 학습 방식 | 증강 | 정확도 | Params | MACs | 크기 | Latency |
|---|---|---|---|---|---|---|---|
| VGG16 | 전이학습 | X | TODO | | | | |
| VGG16 | 파인튜닝 | O | TODO | | | | |
| ResNet18 | 전이학습 | X | TODO | | | | |
| ResNet18 | 파인튜닝 | O | TODO | | | | |

**최종 선정 모델:** TODO (선정 이유 1~2줄)

---

## 4. 소프트웨어 구성도

```mermaid
flowchart LR
    subgraph IN[입력]
        A1[이미지 파일 / 웹캠 스냅샷]
        A2[휴대폰 영상 mp4·mov]
        A3[웹캠 스트림]
    end
    subgraph PRE[전처리]
        B1[EXIF·영상 회전 보정<br/>영상 프레임 BGR→RGB]
        B2[가운데 영역 자르기<br/>옵션 / 가이드 박스]
        B3["Resize(256) → CenterCrop(224)<br/>ImageNet 정규화"]
    end
    subgraph MODEL[모델 · model_loader.py / predictor.py]
        C1[ResNet / VGG<br/>config.yaml로 교체]
        C2[softmax 또는 sigmoid<br/>→ 양극 확률]
    end
    subgraph POST[후처리]
        D1[임계값 미만 → 불확실]
        D2[영상: 구간 묶기<br/>짧은 조각 병합 · video.py]
        D3[웹캠: 이동 평균 · webcam.py]
    end
    subgraph UI[Gradio UI · app.py]
        E1[결과 카드 · 확률 막대]
        E2[라벨 입힌 영상 · 그래프 · 요약]
        E3[실시간 판별 화면]
    end
    A1 & A2 & A3 --> B1 --> B2 --> B3 --> C1 --> C2 --> D1
    D1 --> E1
    D1 --> D2 --> E2
    D1 --> D3 --> E3
```

- 모델은 앱 시작 시 **한 번만** 로드하고 `model.eval()` + `torch.inference_mode()`로 추론합니다.
- 전처리는 학습 때의 **검증용 transform과 똑같이** `config.yaml`에서 읽습니다.
- 추론 시간은 워밍업을 마친 뒤 측정합니다. 노트북 GPU가 잠깐 쉬어 절전 상태가 되면 다시 워밍업한 뒤 측정합니다.

---

## 5. 설치 및 실행 (Windows 기준)

**요구 사항:** Python 3.10 ~ 3.12 (GPU가 없어도 CPU로 동작)

```powershell
git clone <저장소 주소>
cd <저장소 폴더>

python -m venv .venv
.venv\Scripts\activate

# (NVIDIA GPU가 있을 때만) CUDA 빌드 PyTorch를 먼저 설치 — https://pytorch.org 참고. CPU만 쓰면 이 줄은 건너뜀
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
python app.py
```

브라우저에서 **http://127.0.0.1:7860** 을 엽니다. (외부 공유 `share=True`는 사용하지 않습니다.)

macOS / Linux는 활성화 명령만 `source .venv/bin/activate`로 바꾸면 됩니다.

### 가중치 파일 받기

학습된 가중치(`.pth`)는 용량 때문에 Git에 올리지 않습니다.

1. TODO: 가중치 다운로드 링크 (Google Drive 등)
2. 받은 파일을 `weights/best_model.pth`로 저장
3. `python app.py` 실행 → 상단에 모델 이름·파라미터 수·디바이스와 가중치 파일 이름이 표시되고, 빨간 오류 안내가 없으면 성공
   (전체 모델 파일을 `trust_full_model: true`로 불러온 경우에는 그 사실을 알리는 노란 안내가 항상 뜹니다)

가중치가 없으면 **더미 모델**(ImageNet ResNet18 + 무작위 분류층)로 실행되고 화면 상단에 경고가 뜹니다. UI 확인용이며 결과는 의미가 없습니다.

### 다른 모델로 바꾸기

코드 수정 없이 `config.yaml`만 고칩니다.

```yaml
model:
  arch: resnet18                 # torchvision 이름 (resnet50, vgg16 ...)
  weights: weights/best_model.pth
  num_outputs: 2                 # 2 = softmax, 1 = sigmoid
  class_names: ["negative", "positive"]   # 출력 인덱스 순서 (ImageFolder = 폴더명 알파벳 순)
  positive_class: positive
preprocess:                      # 학습 때 검증용 transform과 똑같이
  resize: 256
  center_crop: 224
```

가중치와 모델 구조가 안 맞으면(키 불일치, 출력 개수 불일치, 손상된 파일) 원인을 화면 상단과 콘솔에 보여 주고 **판별을 막습니다.** 무작위 분류층으로 그럴듯한 결과를 내지 않습니다.

### 테스트

```powershell
pytest
```

더미 모델로 전처리, 확률 계산, 가중치 로드(DataParallel 접두사, 분류층 구조 불일치, 출력 개수 불일치, 전체 모델 파일, 손상된 파일), 영상 처리(구간 병합, 길이 제한), 웹캠 처리를 확인합니다 (27개).

---

## 6. 폴더 구조

```
.
├─ app.py                 # Gradio 앱 진입점 (python app.py)
├─ config.yaml            # 모델 경로·구조·클래스 순서·전처리·임계값
├─ requirements.txt
├─ pytest.ini
├─ src/
│  ├─ config.py           # 설정 읽기·검증
│  ├─ model_loader.py     # 체크포인트 → 모델 (더미 모드, strict 로드)
│  ├─ preprocess.py       # 학습과 동일한 전처리, EXIF 회전, 가운데 자르기
│  ├─ predictor.py        # 이미지 1장 예측, 확률, latency
│  ├─ video.py            # 영상 샘플링·예측·결과 영상(H.264)·구간 요약·그래프
│  ├─ webcam.py           # 웹캠 프레임 처리, 이동 평균
│  └─ ui_utils.py         # 라벨 색/문구, 결과 카드 HTML, 프레임 오버레이
├─ weights/               # 가중치 (.pth는 Git 제외)
├─ samples/               # 데모용 예시 이미지/영상 (넣으면 자동으로 예시 목록에 뜸)
├─ docs/                  # README·발표용 스크린샷
├─ outputs/               # 결과 영상 (Git 제외)
└─ tests/test_predictor.py
```

---

## 7. 한계 및 개선 방향

- **촬영 조건:** 학습 데이터와 조명·거리·배경이 크게 다르면 확신도가 떨어집니다. 이때 "불확실"로 표시되며, 가운데 영역만 판별 옵션이나 가이드 박스로 건전지를 크게 찍으면 나아집니다.
- **건전지 종류:** 학습에 없던 크기·브랜드의 건전지는 틀릴 수 있습니다.
- TODO: 발표 전 리허설(처음 보는 건전지 촬영)에서 틀린 사례와 원인(조명·거리·각도)을 정리해 채운다.
- 개선 방향: 건전지 위치를 먼저 찾는 검출 단계 추가, 다양한 조건의 데이터 추가 수집.

---

## 8. 팀원 및 역할

| 이름 | 역할 |
|---|---|
| 강대현 | 웹앱 개발(Gradio UI, 영상·웹캠 처리), 데모, 발표 자료 |
| 김세형 | 데이터 수집, 모델 학습·실험 (VGG / ResNet, 전이학습 vs 파인튜닝, 증강 비교) |
