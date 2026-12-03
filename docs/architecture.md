# 소프트웨어 구성도

건전지 단면 이미지를 받아 **양극(+) / 음극(−) / 불확실**로 판정하는 웹앱의 처리 흐름입니다.
세 가지 입력(이미지, 영상, 웹캠)은 모두 같은 전처리와 같은 모델을 거치고, 후처리만 입력에 따라 다릅니다.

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

## 단계별 설명

| 단계 | 하는 일 | 코드 |
|---|---|---|
| ① 입력 | 이미지 탭은 업로드·웹캠 스냅샷 1장, 영상 탭은 휴대폰 영상(30초 넘으면 앞 30초만), 웹캠 탭은 0.2초마다 들어오는 프레임 | [app.py](../app.py) |
| ② 이미지 읽기 | 휴대폰 사진의 EXIF 회전 정보를 반영하고 RGB로 바꾼다 | [src/preprocess.py](../src/preprocess.py) `load_image` |
| ② 영상 프레임 | 세로 영상의 회전 메타데이터를 반영해 읽고, OpenCV의 BGR을 RGB로 바꾼다. 30fps 영상이면 6프레임마다 1장(초당 5장)만 판별 | [src/video.py](../src/video.py) `open_video`, `process_video` |
| ② 가이드 박스 크롭 | 학습 이미지는 건전지가 화면 대부분을 차지하므로, 화면 가운데 정사각형(짧은 변의 60%)만 잘라 넣는다. 영상·웹캠은 기본으로 켜져 있고 이미지는 선택 | [src/preprocess.py](../src/preprocess.py) `center_square_box` |
| ② 텐서 변환 | `Resize((224, 224))` → `ToTensor()` → `Normalize(0.5, 0.5)`. 팀원 학습 코드의 검증용 transform과 픽셀 단위로 같음 (테스트로 확인) | [src/preprocess.py](../src/preprocess.py) `build_transform` |
| ③ 모델 | ResNet34 파인튜닝 모델(test 정확도 92.41%). 출력 2개 → Softmax. 앱 시작 시 한 번만 불러온다 | [src/model_loader.py](../src/model_loader.py), [src/predictor.py](../src/predictor.py) |
| ④ 불확실 판정 | 두 확률 중 큰 쪽이 0.70보다 낮으면 "불확실"로 표시 (같은 은색 건전지에서 음극을 양극으로 보는 약점 대비) | [src/predictor.py](../src/predictor.py) `status_from_prob` |
| ④ 이동평균 | 프레임마다 결과가 깜빡이지 않게 최근 5프레임 확률을 평균 내서 판정 | [src/video.py](../src/video.py) `smooth_at`, [src/webcam.py](../src/webcam.py) `smooth` |
| ④ 구간 묶기 | 같은 판정이 이어진 프레임을 구간으로 묶고, 0.5초보다 짧은 구간은 앞뒤 중 더 긴 구간에 합친다 | [src/video.py](../src/video.py) `build_segments` |
| ⑤ 화면 | 결과 카드·확률 막대, 라벨을 입힌 결과 영상, 시간대별 확률 그래프(프레임별 값 + 이동평균), 구간 요약 표 | [src/ui_utils.py](../src/ui_utils.py), [src/video.py](../src/video.py) `timeline_figure` |

설정값(크롭 비율, 임계값, 이동평균 길이 등)은 모두 [config.yaml](../config.yaml)에서 읽으므로 코드를 고치지 않고 바꿀 수 있습니다.
