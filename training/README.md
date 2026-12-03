# ResNet18 / ResNet34 / ResNet50 / VGG19 파인튜닝 vs 전이학습 비교 프로젝트

| 노트북 | 내용 |
|---|---|
| `01_resnet18_finetune.ipynb` | ResNet18 파인 튜닝 (전체 파라미터 학습) |
| `02_resnet18_transfer.ipynb` | ResNet18 전이 학습 (`fc`만 학습) |
| `03_vgg19_finetune.ipynb` | VGG19-BN 파인 튜닝 (전체 파라미터 학습) |
| `04_vgg19_transfer.ipynb` | VGG19-BN 전이 학습 (`classifier[6]`만 학습) |
| `06_resnet34_finetune.ipynb` | ResNet34 파인 튜닝 (전체 파라미터 학습) |
| `07_resnet50_finetune.ipynb` | ResNet50 파인 튜닝 (전체 파라미터 학습) |
| `05_compare_models.ipynb` | 6개 모델 비교 그래프 + 최종 모델 선정 (01~04, 06~07 실행 후 마지막에 실행) |

## 실행 방법 (Google Colab, T4 GPU)
1. `project` 폴더를 구글 드라이브 `MyDrive/project` 에 업로드
2. 데이터: `data/` 폴더 (원본 `c:\CV\양극`, `c:\CV\음극` 각 220장을 6:2:2로 나눈 것, positive=양극, negative=음극)
   - 모든 이미지는 224x224로 저장 (11MB). 드라이브에는 `data/`만 올리면 됨
   - 멀리서 찍은 사진(11/25, 240장): OWLv2 객체 탐지("battery")로 건전지를 찾아, 건전지 중심 + 긴 변 1.5배 정사각형으로 크롭 후 224
   - 가까이서 찍은 사진(11/29, 200장): 크롭 없이 전체를 224x224로 축소 (단자가 가장자리에 있는 사진이 있어 크롭하면 잘림)
   - 크롭 결과 전체: `viz/04_far_crops_all240.jpg`
   - **연사 묶음 단위 분할**: 2초 이내 연속 촬영된 사진은 거의 같은 사진이므로 같은 split에만 들어가게 나눔 (train/test 누수 방지). 촬영일(11/25, 11/29)별로도 고르게 배분
   - 어떤 원본이 어디로 갔는지: `data/split_manifest.json`
   ```
   data/
     train/  positive/ 131   negative/ 135   ← 학습
     val/    positive/  45   negative/  50   ← 에폭별 검증, best 가중치 선택
     test/   positive/  44   negative/  35   ← 최종 정확도 (모델 비교 기준)
   ```
3. 각 노트북: 런타임 > 런타임 유형 변경 > **T4 GPU** 선택 후 01 → 04, 06 → 07 순서로 전체 실행
   - **증강 유무 비교**(선택, 이번 실험에서는 하지 않음): 설정 셀의 `AUGMENT = False`로 바꿔 한 번 더 실행 → `_noaug` 결과가 따로 저장됨
4. `05_compare_models.ipynb` 실행 → 비교표, 그래프, 최종 모델 선정, **`final/` 산출물 생성**
   - 노트북 하나만 돌린 상태에서도 실행 가능 → 웹앱 연동 테스트용 중간 모델이 바로 만들어짐

## 실험 결과 (Colab T4, 증강 O, test 79장)
- 진행 상태: 01~04, 06, 07 Colab T4 학습 완료(2026-12-02) → 6개 결과로 `05` 재실행 완료, `final/`은 **ResNet34 파인튜닝** 기준으로 갱신됨 (웹앱 `weights/model.pth`, `weights/model_info.json`)
- 증강을 끈 비교(`AUGMENT = False`)는 하지 않았음. 아래 6개 조합 모두 증강 O

| 모델 | Test 정확도 | Val 정확도 | Params | MACs | 크기 | Latency GPU | Latency CPU |
|---|---|---|---|---|---|---|---|
| **ResNet34 파인튜닝** | **92.41%** (73/79) | 82.11% | 21.3M | 3.66G | 81MB | 4.57ms | 99ms |
| ResNet50 파인튜닝 | 91.14% (72/79) | 82.11% | 23.5M | 4.09G | 90MB | 6.48ms | 114ms |
| VGG19-BN 파인튜닝 | 88.61% (70/79) | 83.16% | 139.6M | 19.64G | 533MB | 11.95ms | 535ms |
| ResNet18 파인튜닝 | 83.54% (66/79) | 78.95% | 11.2M | 1.81G | 43MB | 3.21ms | 65ms |
| VGG19-BN 전이학습 | 82.28% (65/79) | 82.11% | 139.6M | 19.64G | 533MB | 11.92ms | 504ms |
| ResNet18 전이학습 | 75.95% (60/79) | 74.74% | 11.2M | 1.81G | 43MB | 3.29ms | 64ms |

- 05의 선정 규칙을 적용하면 **ResNet34 파인튜닝**: ResNet50과 test 1장 차이라 동급으로 보고, GPU Latency가 더 짧은 모델 선택
- ResNet34의 오답 6장은 모두 멀리서 찍은(크롭) 음극 사진을 양극으로 예측한 것. ResNet50 오답 7장은 멀리 5장 / 가까이 2장
- 해석 주의: test가 79장이라 1장이 약 1.3%p이고, val과 test 정확도 차이가 큼. 최종 모델도 test 정확도로 골랐으므로 실제 성능은 이보다 낮을 수 있음
- 학습 시간(05의 Train time)은 epoch 시간 중앙값 × epoch 수로 계산 (일부 epoch이 30초 이상 멈춘 영향 제외)

## 결과 (`project/results/`, 조합별)
- `<모델>.json` : 정확도, Params, MACs, 사이즈, GPU/CPU Latency, 학습 기록, 설정, class_to_idx, 버전
- `<모델>_best.pth` : val 정확도가 가장 높은 epoch의 가중치 (state_dict)
- `<모델>_curve.png`, `_confusion.png`, `_predictions.png`, `_misclassified.png`, `_test_predictions.csv`

## 팀원 전달용 산출물 (`project/final/`, 05 노트북이 자동 생성)
| # | 항목 | 파일 |
|---|---|---|
| 1 | 최종 모델 가중치 | `model.pth` (state_dict) |
| 2 | 모델 구조 + 분류기 교체 코드 | `model_info.json`(`arch`) + `inference.py`의 `build_model()` |
| 3 | 출력 형태 | 출력 2개 → softmax (`model_info.json`의 `output`) |
| 4 | 클래스 순서 | `model_info.json`의 `class_to_idx` = `{'negative': 0, 'positive': 1}` |
| 5 | 검증용 전처리 | `inference.py`의 `preprocess` (Resize(224,224) → ToTensor → Normalize(0.5, 0.5)) |
| 6 | 확인용 이미지와 결과 | `samples/` (양극·음극 각 4장) + `sample_predictions.csv` / `.png` (inference.py 결과 일치 확인 포함) |
| 7 | 라이브러리 버전 | `model_info.json`의 `versions`, `requirements_inference.txt` |
| 8 | 중간 모델 | 아무 노트북 하나 실행 후 05 실행 → `final/` 생성 |
| 9 | 데이터 분할 | `REPORT.md` 1절 |
| 10 | 실험 설정 (epoch, lr, batch, optimizer, 고정 층) | `REPORT.md` 2절 |
| 11 | 조합별 결과표 (6개 조합, 모두 증강 O) | `REPORT.md` 3절, `comparison.csv`, `comparison_bars.png` |
| 12 | 측정 환경 (Latency 장비, MACs 도구) | `REPORT.md` 4절 |
| 13 | 그래프 | `curve.png`, `confusion.png`, `comparison_curves.png`, `comparison_acc_vs_latency.png` |
| 14 | 선정 이유 | `REPORT.md` 5절 (자동 작성, 다듬어서 사용) |
| 15 | 틀린 예시 | `misclassified.png`, `REPORT.md` 7절 (추정 원인은 직접 작성) |
| 16 | 학습 코드 | `01`~`07` 노트북 → 저장소 `training/` 폴더에 업로드 |
| 17 | 학습 환경 | `requirements.txt`, `final/requirements_train.txt` (실제 버전 고정) |

웹앱에서 사용:
```python
from inference import load_model, predict   # final/ 폴더의 inference.py, model.pth, model_info.json 필요
net = load_model()
print(predict(net, 'battery.jpg'))   # {'class': 'positive', 'label_ko': '양극', 'confidence': 0.97, 'probs': {...}}
```
- 학습 이미지는 건전지가 화면 대부분을 차지하는 사진이므로, 웹앱 입력도 단자가 크게 보이게 찍은 사진이어야 정확도가 유지됨

## 공정한 비교를 위한 공통 설정
IMG_SIZE 224, BATCH_SIZE 16, NUM_EPOCHS 15, SGD(lr=0.001, momentum=0.9), SEED 123 (각 노트북 설정 셀에서 변경 가능. 바꾸면 6개 모두 똑같이 바꾸기)

## 전처리 / 증강
- 검증/테스트: 크롭 없이 전체를 224x224로 축소 (CenterCrop은 가장자리에 있는 단자를 잘라버리므로 사용 안 함)
- 훈련: Resize(256x256) → RandomCrop(224) → 좌우반전 → 90도 회전(0/90/180/270) → 작은 RandomErasing
