# 건전지 단자(양극/음극) 분류 - 실험 결과

## 1. 데이터 분할 (클래스별 장수)
| split | negative | positive | total |
|---|---|---|---|
| train | 135 | 131 | 266 |
| val | 50 | 45 | 95 |
| test | 35 | 44 | 79 |

- 2초 이내 연속 촬영 사진은 같은 split에만 들어가도록 묶음 단위로 분할 (train/test 누수 방지)
- 멀리서 찍은 사진(11/25)은 건전지 중심으로 크롭, 가까이서 찍은 사진(11/29)은 전체 축소, 모두 224x224

## 2. 실험 설정
| model | augment | epochs | lr | batch | optimizer | frozen layers |
|---|---|---|---|---|---|---|
| resnet18_finetune | O | 15 | 0.001 | 16 | SGD(lr=0.001, momentum=0.9) | 없음 (전체 파라미터 학습) |
| resnet18_transfer | O | 15 | 0.001 | 16 | SGD(lr=0.001, momentum=0.9) | fc를 제외한 전체 (conv1, bn1, layer1~layer4) |
| resnet34_finetune | O | 15 | 0.001 | 16 | SGD(lr=0.001, momentum=0.9) | 없음 (전체 파라미터 학습) |
| resnet50_finetune | O | 15 | 0.001 | 16 | SGD(lr=0.001, momentum=0.9) | 없음 (전체 파라미터 학습) |
| vgg19_finetune | O | 15 | 0.001 | 16 | SGD(lr=0.001, momentum=0.9) | 없음 (전체 파라미터 학습) |
| vgg19_transfer | O | 15 | 0.001 | 16 | SGD(lr=0.001, momentum=0.9) | classifier[6]을 제외한 전체 (features 전체, classifier[0]~[5]) |

- 손실 함수: CrossEntropyLoss, 출력: 2 logits -> softmax (CrossEntropyLoss), argmax = 예측 클래스
- 검증용 전처리: `Compose( Resize(size=(224, 224), interpolation=bilinear, max_size=None, antialias=True) ToTensor() Normalize(mean=0.5, std=0.5) )`
- 학습용 증강(AUGMENT=O): Resize(256) → RandomCrop(224) → 좌우반전 → 90도 회전 → RandomErasing(작게)

## 3. 조합별 결과표
| model | Augment | Accuracy (%) | Params (M) | MACs (G) | Size (MB) | Latency GPU (ms) | Latency CPU (ms) |
|---|---|---|---|---|---|---|---|
| resnet18_finetune | O | 83.54 | 11.18 | 1.81 | 42.72 | 3.21 | 65.49 |
| resnet18_transfer | O | 75.95 | 11.18 | 1.81 | 42.72 | 3.29 | 63.93 |
| resnet34_finetune | O | 92.41 | 21.29 | 3.66 | 81.34 | 4.57 | 99.38 |
| resnet50_finetune | O | 91.14 | 23.51 | 4.09 | 90.00 | 6.48 | 114.41 |
| vgg19_finetune | O | 88.61 | 139.59 | 19.64 | 532.57 | 11.95 | 535.14 |
| vgg19_transfer | O | 82.28 | 139.59 | 19.64 | 532.57 | 11.92 | 503.80 |

- Accuracy: test 정확도 (val 정확도가 가장 높은 epoch의 가중치)

## 4. 측정 환경
- GPU Latency: Tesla T4 / CPU Latency: Intel(R) Xeon(R) CPU @ 2.00GHz (1 threads)
- 측정 방식: batch=1, 1x3x224x224, forward only (전처리 제외), GPU: warmup 50 + 300회 CUDA Event 평균 / CPU: warmup 5 + 30회 평균
- MACs: torchinfo 1.8.0 (summary().total_mult_adds), 입력 1x3x224x224
- 모델 크기: state_dict .pth 파일 크기 (FP32)
- 버전: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130

## 5. 최종 모델: ResNet34 Fine-tune (`resnet34_finetune`)
- test 정확도 92.41%로 전체 조합 중 가장 높다.
- 정확도 동급 후보(ResNet50 Fine-tune) 중 GPU Latency가 4.57ms로 가장 짧다.
- Params 21.3M, MACs 3.66G, 모델 크기 81MB(가장 큰 모델의 15%), CPU Latency 99ms로 웹앱 탑재 시 메모리와 응답 시간 부담이 작다.

## 6. 그래프
- 학습 곡선: `curve.png` / 혼동 행렬: `confusion.png`
- 조합 비교: `comparison_bars.png`, `comparison_curves.png`, `comparison_acc_vs_latency.png`

## 7. 틀린 예시 (6 / 79장) - `misclassified.png`
| file | shot | true | pred | confidence |
|---|---|---|---|---|
| 20261125_232231.jpg | far(crop) | negative | positive | 0.98 |
| 20261125_232233.jpg | far(crop) | negative | positive | 0.57 |
| 20261125_232234.jpg | far(crop) | negative | positive | 0.91 |
| 20261125_232235.jpg | far(crop) | negative | positive | 0.55 |
| 20261125_232240.jpg | far(crop) | negative | positive | 0.72 |
| 20261125_232246.jpg | far(crop) | negative | positive | 0.84 |

- 추정 원인: (이미지를 보고 직접 작성. 예: 멀리서 찍어 해상도가 낮음 / 단자에 빛 반사 / 포장지로 단자가 가려짐)
