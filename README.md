# 🔋 건전지 극성(+/−) 판별 웹앱

> 건전지 단면 사진·영상을 넣으면 **양극(+)** 인지 **음극(−)** 인지 딥러닝 모델(ResNet34 파인튜닝)이 판별해 주는 로컬 웹앱
> 2026 컴퓨터비전응용 팀 프로젝트 · 1조 (강대현, 김세형)

![영상 판별 결과: 시간대별 양극 확률 그래프와 구간 요약](docs/screenshots/tab2_video_chart.png)

*휴대폰으로 즉석 촬영한 영상에서 건전지를 음극 → 양극으로 뒤집은 결과. 옅은 선은 프레임별 값, 굵은 선은 최근 5프레임 이동평균이며 6초 무렵부터 양극으로 바뀝니다.*

---

## 목차

1. [주요 기능](#1-주요-기능)
2. [데이터셋](#2-데이터셋)
3. [모델과 실험](#3-모델과-실험)
4. [소프트웨어 구성도](#4-소프트웨어-구성도)
5. [즉석 영상 테스트 결과](#5-즉석-영상-테스트-결과)
6. [설치 및 실행](#6-설치-및-실행)
7. [폴더 구조](#7-폴더-구조)
8. [한계 및 개선 방향](#8-한계-및-개선-방향)
9. [팀원 및 역할](#9-팀원-및-역할)

---

## 1. 주요 기능

탭 3개로 구성되어 있고, 세 탭 모두 같은 전처리와 같은 모델을 씁니다.

| 탭 | 입력 | 출력 |
|---|---|---|
| 📷 **이미지 판별** | 사진 업로드 / 웹캠 스냅샷 / 붙여넣기 / 예시 사진 클릭 | 결과 카드(**양극 빨강 · 음극 파랑 · 불확실 회색**), 클래스별 확률, 추론 시간 |
| 🎬 **영상 판별** (데모 주력) | 휴대폰으로 즉석 촬영한 mp4 / mov | 라벨 띠를 입힌 결과 영상, 시간대별 양극 확률 그래프, 구간별 판정 표 |
| 🎥 **실시간 웹캠** | 노트북 웹캠 스트리밍 | 가이드 박스 안만 판별, 최근 5프레임 평균으로 깜빡임 없이 표시 |

### 📷 이미지 판별

![이미지 판별 탭](docs/screenshots/tab1_image.png)

- 확신도(두 클래스 중 큰 쪽 확률)가 **70% 미만이면 "불확실"** 로 표시해 억지로 맞히지 않습니다.
- 휴대폰 사진의 EXIF 회전 정보를 자동으로 반영합니다.
- 아래 예시 사진 8장을 클릭하면 바로 판별됩니다.

### 🎬 영상 판별

![영상 판별 탭](docs/screenshots/tab2_video_top.png)

- 초당 5프레임을 판별하고, 원본 영상에 **노란 가이드 박스**와 **라벨 띠**를 그려 결과 영상을 만듭니다.
- 학습 사진은 건전지가 화면 대부분을 차지하므로, 기본으로 **화면 가운데 정사각형(짧은 변의 60%)만 잘라서** 판별합니다.
- 라벨 띠와 구간 요약은 **최근 5프레임(약 1초) 이동평균**으로 판정하고, 0.5초보다 짧은 구간은 앞뒤 구간에 합칩니다. 그래프에는 프레임별 원래 값과 이동평균을 함께 그립니다 (맨 위 그림).
- 휴대폰 세로 영상의 회전 정보를 반영하고, 30초보다 긴 영상은 앞 30초만 처리하며 안내 문구를 띄웁니다.

### 🎥 실시간 웹캠

![실시간 웹캠 탭](docs/screenshots/tab3_webcam.png)

- 화면 가운데 가이드 박스 안만 잘라서 0.2초마다 판별하고, 최근 5프레임 평균으로 결과를 표시합니다.

### 공통

- 모델은 앱 시작 시 **한 번만** 불러오고, 화면 상단에 모델 구조·파라미터 수·디바이스를 보여 줍니다.
- 잘못된 파일(이미지가 아닌 파일, 빈 영상), 가중치 파일 없음·손상 같은 상황에서도 앱이 죽지 않고 **한국어 안내**를 보여 줍니다 (`tests/test_app_errors.py`로 확인).

---

## 2. 데이터셋

| 항목 | 내용 |
|---|---|
| 수집 | 팀원이 건전지 단면을 **직접 촬영**한 원본 **440장** (양극 220 / 음극 220) |
| 클래스 | 2개 — `negative`(음극, 인덱스 0), `positive`(양극, 인덱스 1) |
| 크기 맞추기 | 멀리서 찍은 사진(11/25, 240장)은 건전지를 검출해 중심으로 정사각형 크롭, 가까이서 찍은 사진(11/29, 200장)은 전체를 축소. 모두 224×224로 저장 |
| 분할 | **train 266 / val 95 / test 79** — 연사 묶음 단위 분할 |
| 증강 | **학습 중 실시간 증강** (증강한 사진을 따로 저장하지 않고 매 epoch 무작위로 적용) |

| split | 음극 | 양극 | 합계 | 용도 |
|---|---:|---:|---:|---|
| train | 135 | 131 | 266 | 학습 |
| val | 50 | 45 | 95 | epoch별 검증, 가장 좋은 epoch 가중치 선택 |
| test | 35 | 44 | 79 | 최종 정확도 (모델 비교 기준) |

- **연사 묶음 단위 분할:** 2초 이내에 연속 촬영한 사진은 거의 같은 사진이므로, 한 묶음이 같은 split에만 들어가도록 나눴습니다. 무작위로 나누면 거의 같은 사진이 train과 test에 동시에 들어가 정확도가 부풀려집니다. 원본 → split 매핑: [`training/data/split_manifest.json`](training/data/split_manifest.json)
- **학습 중 실시간 증강:** `Resize(256)` → `RandomCrop(224)` → 좌우 반전 → **90° 단위 회전(0/90/180/270°)** → 작은 `RandomErasing`. 원본 사진의 방향이 클래스별로 쏠려 있어(음극 사진의 79%가 세로) 방향으로 구분하는 지름길 학습을 막기 위해 회전을 넣었습니다.
- 검증·테스트에는 증강 없이 `Resize((224, 224))` → `ToTensor` → `Normalize(0.5, 0.5)`만 적용합니다 (웹앱과 동일).
- 데이터와 학습 노트북: [`training/`](training/)

---

## 3. 모델과 실험

ResNet18과 VGG19-BN은 **전이학습(분류층만 학습)** 과 **파인튜닝(전체 학습)** 을 비교하고, ResNet34·ResNet50은 파인튜닝으로 학습해 모두 6개 조합을 비교했습니다.
모든 조합은 같은 조건(증강 O, 15 epoch, SGD lr 0.001 momentum 0.9, batch 16, CrossEntropyLoss, seed 123)으로 학습했고, val 정확도가 가장 높은 epoch의 가중치로 test 정확도를 쟀습니다.

| 모델 | 학습 방식 | Test 정확도 | Val 정확도 | Params | MACs | 크기 | Latency GPU | Latency CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet34** | **파인튜닝** | **92.41%** (73/79) | 82.11% | **21.29M** | **3.66G** | **81.3MB** | **4.57ms** | **99.4ms** |
| ResNet50 | 파인튜닝 | 91.14% (72/79) | 82.11% | 23.51M | 4.09G | 90.0MB | 6.48ms | 114.4ms |
| VGG19-BN | 파인튜닝 | 88.61% (70/79) | 83.16% | 139.59M | 19.64G | 532.6MB | 11.95ms | 535.1ms |
| ResNet18 | 파인튜닝 | 83.54% (66/79) | 78.95% | 11.18M | 1.81G | 42.7MB | 3.21ms | 65.5ms |
| VGG19-BN | 전이학습 | 82.28% (65/79) | 82.11% | 139.59M | 19.64G | 532.6MB | 11.92ms | 503.8ms |
| ResNet18 | 전이학습 | 75.95% (60/79) | 74.74% | 11.18M | 1.81G | 42.7MB | 3.29ms | 63.9ms |

- 측정 환경 (Colab): GPU Tesla T4 / CPU Intel Xeon 2.0GHz 1스레드, batch 1, 입력 1×3×224×224, 전처리 제외 (GPU: 워밍업 50 + 300회 평균, CPU: 워밍업 5 + 30회 평균)
- MACs: torchinfo 1.8.0 / 크기: state_dict `.pth` 파일 크기(FP32)
- 증강을 끈 비교 실험은 하지 않았습니다. 모든 조합이 증강 O 조건입니다.
- 실험 보고서: [`docs/model/REPORT.md`](docs/model/REPORT.md) · 원본 수치: [`docs/model/comparison.csv`](docs/model/comparison.csv)

### 최종 선정: ResNet34 파인튜닝

**정확도가 비슷한 모델 중 가장 가볍고 빠름, 검증 정확도로 봐도 같은 결론.**

- **test 기준:** ResNet34(92.41%)와 ResNet50(91.14%)은 test 79장 중 1장 차이라 동급으로 봤고, 그중 ResNet34가 GPU latency(4.57ms vs 6.48ms)·크기·MACs 모두 더 작습니다.
- **val 기준:** VGG19-BN 파인튜닝 83.2%, ResNet34·ResNet50 파인튜닝·VGG19-BN 전이학습 82.1%로 1장 차이 이내이고, 그중 ResNet34가 가장 가볍고 빠릅니다. ResNet18은 더 가볍지만 val 78.9%로 낮습니다.
- 파인튜닝이 전이학습보다 ResNet18에서 +7.6%p, VGG19-BN에서 +6.3%p 높았습니다. ImageNet 특징만으로는 단자 모양 차이를 잘 구분하지 못해, 전체 층을 이 데이터에 맞추는 효과가 컸습니다.

| 정확도 vs Latency | 혼동 행렬 (ResNet34, test 79장) |
|---|---|
| ![정확도 vs latency](docs/model/comparison_acc_vs_latency.png) | ![혼동 행렬](docs/model/confusion.png) |

- test에서 틀린 6장은 **모두 같은 은색 건전지의 음극 사진을 양극으로 판단**한 경우입니다 ([`misclassified.png`](docs/model/misclassified.png)). 양극 사진은 44장 모두 맞혔습니다.

### 웹앱과 학습 코드의 일치 확인

웹앱 전처리는 학습 때 검증용 transform과 **똑같습니다** (`Resize((224, 224))` → `ToTensor()` → `Normalize(0.5, 0.5)`, ImageNet 정규화 아님).
[`tests/test_samples.py`](tests/test_samples.py)가 전처리 결과 텐서가 팀원 코드([`reference/inference.py`](reference/inference.py))와 **픽셀 단위로 같은지**, `samples/` 8장의 예측이 팀원 결과([`samples/sample_predictions.csv`](samples/sample_predictions.csv))와 **같은 클래스·확률 차이 0.0005 이내인지** 확인합니다.

---

## 4. 소프트웨어 구성도

```mermaid
flowchart LR
    subgraph IN["① 입력"]
        direction TB
        IMG["이미지<br/>jpg / png 업로드 · 웹캠 스냅샷"]
        VID["영상<br/>mp4 / mov 즉석 촬영<br/>최대 30초"]
        CAM["실시간 웹캠<br/>0.2초마다 1프레임"]
    end

    subgraph PRE["② 전처리"]
        direction TB
        LOAD["이미지 읽기<br/>EXIF 회전 보정 · RGB 변환"]
        FRAME["영상 프레임 읽기<br/>회전 메타데이터 보정<br/>BGR → RGB · 초당 5장 샘플링"]
        CROP["가이드 박스 크롭<br/>가운데 정사각형<br/>짧은 변의 60%"]
        TF["Resize 224×224<br/>ToTensor<br/>Normalize mean 0.5 · std 0.5"]
    end

    subgraph MODEL["③ 모델"]
        direction TB
        NET["ResNet34 파인튜닝<br/>fc = Linear 512 → 2"]
        SM["Softmax<br/>음극 확률 · 양극 확률"]
    end

    subgraph POST["④ 후처리"]
        direction TB
        TH["불확실 판정<br/>큰 쪽 확률이 0.70 미만이면 불확실"]
        MA["이동평균<br/>최근 5프레임 ≈ 1초"]
        SEG["구간 묶기<br/>0.5초 미만 구간은 이웃에 병합"]
    end

    subgraph UI["⑤ 화면 (Gradio)"]
        direction TB
        CARD["결과 카드<br/>양극 빨강 · 음극 파랑 · 불확실 회색<br/>클래스별 확률 · 추론 시간"]
        VOUT["결과 영상 · 라벨 띠<br/>시간대별 확률 그래프<br/>구간 요약 표"]
        COUT["판별 화면<br/>가이드 박스 · 라벨 띠"]
    end

    IMG --> LOAD
    LOAD -->|"선택: 가운데만 판별"| CROP
    LOAD --> TF
    VID --> FRAME --> CROP
    CAM --> CROP
    CROP --> TF
    TF --> NET --> SM --> TH

    TH -->|"이미지"| CARD
    TH -->|"영상"| MA
    TH -->|"웹캠"| MA
    MA -->|"영상"| SEG --> VOUT
    MA -->|"웹캠"| CARD
    MA -->|"웹캠"| COUT
```

단계별 설명과 코드 위치: [`docs/architecture.md`](docs/architecture.md)

이 PC(Ryzen 5 5600H / RTX 3050 Laptop)에서 이미지 1장 처리 시간(전처리 포함, 워밍업 5회 후 30회 평균)은 **GPU 약 9~11ms, CPU 약 59~65ms**입니다. 자세한 측정: [`docs/app_latency.md`](docs/app_latency.md) (`python scripts/measure_latency.py`로 다시 잴 수 있음)

---

## 5. 즉석 영상 테스트 결과

처음 보는 건전지를 휴대폰으로 즉석 촬영한 세로 영상 5개를 **영상 판별** 기능(기본 설정 그대로)으로 돌려 정답과 비교했습니다.

| 영상 | 정답 | 맞은 프레임 비율 | 틀림 | 불확실 | 비고 |
|---|---|---:|---:|---:|---|
| 양극 | 전체 양극 | **100%** (37/37) | 0 | 0 | 0~3초는 크롭 안에 단자 없이 바닥만 보였는데도 양극으로 판정 |
| 음극 → 양극 | 0~5초 음극, 6초~ 양극 (5~6초 제외) | **79%** (42/53) | 4 | 7 | |
| 음극 (카드 배경) | 전체 음극 | **79%** (33/42) | 0 | 9 | 틀린 프레임 없음 |
| 은색 음극 ① | 전체 음극 | **23%** (11/47) | 16 | 20 | test에서 틀린 것과 같은 유형 |
| 은색 음극 ② | 전체 음극 | **52%** (28/54) | 2 | 24 | 3~5초 박스 이탈, 8초부터 손으로 집음. 이 구간을 빼면 77%, 틀림 0 |
| **전체** | | **65%** (151/233) | 22 | 60 | 양극·음극으로 답한 프레임만 보면 87% |

- 맞은 비율 = 맞은 프레임 / 평가 프레임. 불확실 프레임은 틀림으로 세지 않고 따로 셌습니다.
- 영상별 예측 구간, 이동평균 기준 비교: [`docs/demo_test.md`](docs/demo_test.md) (`python scripts/evaluate_demo_videos.py`로 다시 만들 수 있음)

---

## 6. 설치 및 실행

**요구 사항:** Windows 기준, Python 3.10 ~ 3.12. GPU가 없어도 CPU로 동작합니다.

```powershell
git clone https://github.com/Naeos/computer_vision.git
cd computer_vision

python -m venv .venv
.venv\Scripts\activate

# (NVIDIA GPU가 있을 때만) CUDA 빌드 PyTorch를 먼저 설치 — https://pytorch.org 참고. CPU만 쓰면 건너뜀
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

### 가중치 파일(model.pth) 받기

학습된 가중치 `model.pth`(약 85MB)는 Git에 올리지 않고 **GitHub Releases v1.0**에 첨부했습니다.

1. [Releases v1.0](https://github.com/Naeos/computer_vision/releases/tag/v1.0) 페이지에서 `model.pth`를 내려받습니다.
   PowerShell로 받으려면:
   ```powershell
   Invoke-WebRequest https://github.com/Naeos/computer_vision/releases/download/v1.0/model.pth -OutFile weights\model.pth
   ```
2. **`weights/model.pth`** 위치에 둡니다. (`weights/model_info.json`은 저장소에 들어 있습니다)
3. 제대로 받았는지 확인합니다. 가중치가 없을 때 건너뛰지 않고 실패하도록 `REQUIRE_WEIGHTS=1`을 켭니다.
   ```powershell
   $env:REQUIRE_WEIGHTS=1; pytest tests/test_samples.py
   ```
   `skipped`·`failed` 없이 모두 `passed`면 samples 8장 결과가 팀원 결과와 같은 것입니다.

가중치가 없으면 **더미 모델**(ImageNet ResNet18 + 무작위 분류층)로 실행되고 화면 상단에 경고가 뜹니다. 화면 확인용이며 결과는 의미가 없습니다.

### 실행

```powershell
python app.py
```

브라우저에서 **http://127.0.0.1:7860** 을 엽니다. 아래처럼 상단에 `모델 resnet34 · 파라미터 21.29M · 가중치 model.pth`가 보이고 노란/빨간 경고가 없으면 정상입니다.

![정상 실행 화면 상단](docs/screenshots/app_header.png)

### 설정 바꾸기

경로·클래스 순서·전처리·임계값·크롭 비율·이동평균 길이 등은 모두 [`config.yaml`](config.yaml)에서 읽습니다. 코드를 고치지 않고 다른 모델로 바꿀 수 있고, 가중치와 구조가 맞지 않으면(키 불일치, 출력 개수 불일치, 손상된 파일) 원인을 보여 주고 판별을 막습니다.

### 테스트

```powershell
pytest
```

| 파일 | 확인하는 것 |
|---|---|
| `tests/test_samples.py` | 팀원 모델과 설정·전처리·samples 8장 예측 일치 (가중치가 없으면 해당 항목 건너뜀) |
| `tests/test_predictor.py` | 더미 모델로 전처리, 확률 계산, 가중치 로드 예외, 영상·웹캠 처리 |
| `tests/test_crop.py` | 영상·웹캠에서 가이드 박스 영역만 모델에 들어가는지, 디버그 크롭 저장 |
| `tests/test_segments.py` | 이동평균 판정, 짧은 구간 병합, 그래프, 라벨 띠 |
| `tests/test_app_errors.py` | 실제 서버를 띄워 잘못된 파일·빈 영상·긴 영상·모델 파일 문제에서 한국어 안내가 뜨는지 |

---

## 7. 폴더 구조

```
.
├─ app.py                    # Gradio 앱 진입점 (python app.py)
├─ config.yaml               # 모델 경로·구조·클래스 순서·전처리·임계값·영상/웹캠 설정
├─ requirements.txt
├─ src/
│  ├─ config.py              # 설정 읽기·검증
│  ├─ model_loader.py        # 체크포인트 → 모델 (strict 로드, 더미 모드)
│  ├─ preprocess.py          # 학습과 동일한 전처리, EXIF 회전, 가운데 크롭
│  ├─ predictor.py           # 이미지 1장 예측, 확률, 불확실 판정, latency
│  ├─ video.py               # 영상 샘플링·예측·이동평균·결과 영상·구간 요약·그래프
│  ├─ webcam.py              # 웹캠 프레임 처리, 이동평균
│  └─ ui_utils.py            # 라벨 색·문구, 결과 카드 HTML, 프레임 위 라벨 띠
├─ reference/inference.py    # 팀원이 준 추론 코드 (전처리 일치 확인 기준)
├─ weights/                  # model.pth (Git 제외, Releases v1.0에서 받기) + model_info.json
├─ samples/                  # 예시 사진 8장 + 팀원 예측 결과 CSV
├─ training/                 # 모델 학습 (팀원)
│  ├─ 01~07_*.ipynb          # 조합별 학습 노트북 + 05 비교·최종 선정
│  ├─ data/                  # train / val / test 이미지 (224×224) + split_manifest.json
│  └─ viz/                   # 데이터 확인용 그림
├─ scripts/
│  ├─ measure_latency.py     # 처리 속도 측정 → docs/app_latency.md
│  └─ evaluate_demo_videos.py# 즉석 영상 테스트 → docs/demo_test.md
├─ docs/
│  ├─ screenshots/           # README·발표용 웹앱 캡처
│  ├─ architecture.md        # 소프트웨어 구성도
│  ├─ app_latency.md         # 처리 속도 측정 결과
│  ├─ demo_test.md           # 즉석 영상 테스트 결과
│  └─ model/                 # 모델 실험 보고서·그래프·CSV
├─ outputs/                  # 결과 영상 (Git 제외)
└─ tests/                    # pytest (6장 표 참고)
```

---

## 8. 한계 및 개선 방향

### 한계

- **은색 건전지 음극:** test에서 틀린 6장이 모두 같은 은색 건전지의 음극 사진을 양극으로 본 경우이고, 즉석 영상에서도 은색 건전지 음극 영상의 맞은 비율이 23%·52%로 가장 낮았습니다. 이 건전지는 음극 가운데에 동그란 눌린 자국이 있어 튀어나온 양극 단자와 비슷해 보이고, 학습 데이터에는 이런 음극이 없었습니다 (추정).
- **손으로 잡은 상태:** 즉석 영상에서 건전지를 손으로 집어 들면 손가락이 크롭 안에 들어와 대부분 "불확실"이 되었습니다 (은색 음극 ② 8초~, 맞은 비율이 이 구간을 빼면 52% → 77%).
- **건전지가 없는 화면:** 모델에는 "건전지 없음" 클래스가 없어서, 가이드 박스 안이 빈 바닥이어도 양극·음극 중 하나로 답합니다 (양극 영상 0~3초).
- **작은 test 데이터:** test가 79장이라 1장이 약 1.3%p입니다. 최종 모델도 test 정확도로 골랐으므로 실제 성능은 92.41%보다 낮을 수 있습니다 (val 정확도는 82.11%).

### 개선 방향

- 은색 건전지처럼 틀린 종류의 음극 사진, 손으로 잡은 사진, 다양한 배경·조명 사진을 추가로 촬영해 다시 학습
- 건전지 위치를 먼저 찾는 검출 단계를 넣거나 "건전지 없음" 클래스를 추가해, 박스를 벗어났을 때 억지로 답하지 않게 하기
- 데이터를 늘린 뒤 test를 키우고, 증강 유무 비교 실험 추가

**데모 촬영 요령:** 건전지 단면을 화면 **가운데에 크게**, 손으로 가리지 않게 바닥에 놓고 찍습니다.

---

## 9. 팀원 및 역할

| 이름 | 역할 |
|---|---|
| 강대현 | 웹앱 개발(Gradio UI, 영상·웹캠 처리), 데모 |
| 김세형 | 모델 학습·실험 (ResNet / VGG, 전이학습 vs 파인튜닝) |
