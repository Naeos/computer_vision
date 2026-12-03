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
   - **증강 유무 비교**(선택): 설정 셀의 `AUGMENT = False`로 바꿔 한 번 더 실행 → `_noaug` 결과가 따로 저장됨
4. `05_compare_models.ipynb` 실행 → 비교표, 그래프, 최종 모델 선정, **`final/` 산출물 생성**
   - 노트북 하나만 돌린 상태에서도 실행 가능 → 웹앱 연동 테스트용 중간 모델이 바로 만들어짐

## 실험 결과 (Colab T4, 증강 O, test 79장)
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
| 11 | 조합별 결과표 (증강 유무 포함) | `REPORT.md` 3절, `comparison.csv`, `comparison_bars.png` |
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

---

## Claude 세션 인계 (Colab/드라이브에서 이어서 작업하는 Claude용)

### 프로젝트 목표
- 건전지 단자 사진을 **양극(positive) / 음극(negative)** 으로 분류하는 이진 분류
- 6개 조합 비교: ResNet18 / VGG19-BN × 파인튜닝 / 전이학습 + ResNet34 / ResNet50 파인튜닝 (+ 선택: 증강 유무)
- 평가 지표: test 정확도, Params, MACs, 모델 크기, Latency(이미지 1장), 이 중 최종 모델 1개 선정
- 환경: Google Colab **T4 GPU**, 프로젝트 경로 `/content/drive/MyDrive/project`
- 코드 스타일 기준: 수업 노트북 ch11(ResNet18/VGG19-BN 분류기 교체), ch12(ImageFolder, 파인튜닝 vs 전이학습). 수업 공통 함수(`fit`, `evaluate_history`, `show_images_labels`, `torch_seed`)와 같은 역할의 함수를 각 노트북 안에 직접 정의함 (외부 pythonlibs 불필요)

### 현재 상태
- 코드와 데이터는 완성. 로컬 CPU에서 사전학습 없이 2 epoch로 5개 노트북 전체 + `AUGMENT=False` 실행까지 오류 없이 통과 확인
- 01~04, 06, 07 Colab T4 학습 완료(2026-12-02). 05는 01~04 결과로만 실행된 상태. **아직 안 한 것: 05 재실행 → `final/` 갱신 (현재 `final/`은 VGG19 기준)**
- 남은 순서: (선택) `AUGMENT=False`로 01~04, 06~07 재실행 → `05` 최종 실행

### 데이터 처리에서 내린 결정 (바꾸지 말 것, 이유 포함)
| 결정 | 이유 |
|---|---|
| 2초 이내 연사 사진을 묶음 단위로 train/val/test 분할 | 연사 사진이 거의 동일해서 무작위 분할 시 test 누수로 정확도가 부풀려짐 |
| 멀리서 찍은 사진(파일명 `20261125_*`, 240장)은 OWLv2로 건전지 검출 후 중심 + 긴 변 1.5배 정사각형 크롭 | 전체를 224로 줄이면 단자가 10~15px로 +/− 구분 불가 |
| 가까이서 찍은 사진(`20261129_*`, 200장)은 크롭 없이 전체를 224x224로 축소 | 단자가 가장자리에 있는 사진이 있어 CenterCrop하면 단자가 잘려 나감 |
| 검증/테스트 전처리: `Resize((224,224))` → ToTensor → `Normalize(0.5, 0.5)` (CenterCrop 없음) | 위와 같은 이유. Normalize 0.5는 수업 코드와 동일 |
| 훈련 증강: Resize(256) → RandomCrop(224) → 좌우반전 → **90도 회전** → RandomErasing(scale 0.02~0.1) | 단자 사진은 방향이 무의미. 원본 사진 방향이 클래스별로 쏠려 있어(음극 79% 세로) 방향으로 구분하는 지름길 학습을 막음. 크롭·Erasing을 약하게 한 건 단자가 잘리거나 가려지지 않게 하려는 것 |
| 모든 이미지는 이미 224x224로 저장됨 | 원본(4000x3000)은 프로젝트 밖으로 옮김 |
| VGG19-BN은 `avgpool = nn.Identity()` | 수업 코드 방식. **입력이 정확히 224x224여야 함** (IMG_SIZE를 바꾸면 VGG 분류기 입력 25088과 안 맞아 에러) |

데이터 구성: `data/{train,val,test}/{negative,positive}` = train 135/131, val 50/45, test 35/44. `class_to_idx = {'negative': 0, 'positive': 1}`. 원본→split 매핑은 `data/split_manifest.json`.

### 학습 설정 (공정 비교를 위해 6개 노트북 모두 동일하게 유지)
- IMG_SIZE 224, BATCH_SIZE 16, NUM_EPOCHS 15, SGD(lr=0.001, momentum=0.9), CrossEntropyLoss, SEED 123
- 파인튜닝: 전체 파라미터 학습 / 전이학습: 분류기(`fc` 또는 `classifier[6]`)만 학습, 나머지 `requires_grad=False`
- train으로 학습 → 매 epoch val로 검증, val 최고 epoch 가중치 저장 → **test는 마지막에 한 번만 평가** (이 값이 비교용 정확도)
- 설정을 바꿔야 하면(예: GPU 메모리 부족으로 배치 축소) **6개 노트북 모두 같은 값으로** 바꾸고, 이미 돌린 조합도 다시 돌려야 공정함

### 지표 측정 방식
- Params: 전체 / 학습 대상 각각
- MACs: `torchinfo.summary(net, (1,3,224,224)).total_mult_adds`
- 모델 크기: 저장된 state_dict `.pth` 파일 크기 (FP32)
- Latency: batch=1, 전처리 제외 순수 forward. GPU는 워밍업 50 + 300회 CUDA Event 평균, CPU는 워밍업 5 + 30회 평균 (웹앱 CPU 서버 참고용)
- 예상값 (구조로 결정됨): ResNet18 약 11.2M params / 1.81 GMACs / 43MB, ResNet34 약 21.3M / 3.66 GMACs / 81MB, ResNet50 약 23.5M / 4.09 GMACs / 90MB, VGG19-BN 약 139.6M / 19.64 GMACs / 533MB. 같은 구조끼리는 파인튜닝·전이학습이 Params/MACs/크기/Latency 동일하고 정확도·학습 시간만 다름

### 최종 모델 선정 규칙 (05 노트북)
- test 정확도 1순위. 최고 정확도와 **test 1장 차이(약 1.3%p) 이내**면 동급으로 보고 GPU Latency → 모델 크기 → MACs 순으로 가벼운 모델 선택
- 선정 이유 2~3줄을 자동 작성 → 사람이 발표용으로 다듬음

### 산출물
- 조합별: `results/<run>.json`, `<run>_best.pth`, `_curve.png`, `_confusion.png`, `_misclassified.png`, `_test_predictions.csv`
- 최종: `final/` (위 "팀원 전달용 산출물" 표 참고). `final/inference.py`가 웹앱용 추론 코드이며, 05 노트북이 inference.py로 샘플을 다시 예측해 노트북 결과와 일치하는지 자동 확인함

### 자주 생길 수 있는 문제
- `FileNotFoundError` (data 경로): 드라이브에 `MyDrive/project/data/train/...` 구조로 올라갔는지 확인. 다른 위치면 각 노트북 `PROJECT_DIR` 수정
- 데이터는 첫 실행 때 `/content/data`로 복사해 사용함. 데이터를 바꿨다면 런타임을 재시작해야 새 데이터가 복사됨
- CUDA OOM (모델을 GPU에 올릴 때부터 발생): 이미 끝난 다른 노트북 커널이 GPU 메모리를 잡고 있는 경우 → 그 커널들을 Restart하고 다시 실행 (배치를 줄일 필요 없음)
- CUDA OOM: VGG19 파인튜닝에서 날 수 있음 → BATCH_SIZE 8로 (6개 모두 동일하게)
- Colab 세션 끊김: 결과는 드라이브 `results/`에 노트북 단위로 저장되므로 끊긴 노트북만 다시 실행
- 그래프 라벨은 Colab 한글 폰트 문제를 피하려고 영어로 표기함 (의도된 것)
- 결과 json이 없는 조합은 05 노트북이 건너뛰고 있는 것만 비교함

### 사용자가 직접 할 일 / Claude가 도울 일
- 학습 결과 해석, `final/REPORT.md`의 선정 이유 다듬기, `misclassified.png` 보고 틀린 원인 추정(멀리서 찍은 사진 해상도, 빛 반사, 포장지 가림 등)
- 웹앱 팀원에게 전달: `model.pth`, `model_info.json`, `inference.py`, `samples/`, `sample_predictions.csv`. 웹앱 입력도 단자가 크게 보이는 사진이어야 함
- 노트북은 원래 생성 스크립트로 만들었지만 지금부터는 **노트북을 직접 수정**하면 됨. 6개 노트북은 모델 정의 셀(+FROZEN_LAYERS)만 다르고 나머지 셀은 동일하므로, 공통 부분을 고칠 때는 6개 모두 똑같이 고칠 것
