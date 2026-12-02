# -*- coding: utf-8 -*-
"""건전지 단자(양극/음극) 분류 추론 코드 - 웹앱 탑재용

필요 파일 (같은 폴더): model.pth, model_info.json
사용법:
    python inference.py image1.jpg image2.jpg
    from inference import load_model, predict
    net = load_model(); print(predict(net, 'image.jpg'))
"""
import json, os, sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, 'model_info.json'), encoding='utf-8') as f:
    INFO = json.load(f)
IDX_TO_CLASS = {int(k): v for k, v in INFO['idx_to_class'].items()}
NAMES_KO = INFO.get('class_names_ko', {})


def build_model(arch, num_classes):
    # 학습 노트북과 같은 구조 (사전학습 가중치는 불필요, model.pth에서 전부 불러옴)
    if arch == 'resnet18':
        net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)                  # 분류기 교체
    elif arch == 'resnet34':
        net = models.resnet34(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)                  # 분류기 교체
    elif arch == 'resnet50':
        net = models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)                  # 분류기 교체
    elif arch == 'vgg19_bn':
        net = models.vgg19_bn(weights=None)
        net.classifier[6] = nn.Linear(net.classifier[6].in_features, num_classes)  # 분류기 교체
        net.avgpool = nn.Identity()                                          # 224x224 입력 전제
    else:
        raise ValueError(f'unknown arch: {arch}')
    return net


# 검증용 전처리 (학습 노트북의 test_transform과 동일)
SIZE = INFO['input_size'][-1]
preprocess = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(0.5, 0.5),
])


def load_model(weight_path=os.path.join(HERE, 'model.pth'), device='cpu'):
    net = build_model(INFO['arch'], INFO['num_classes'])
    net.load_state_dict(torch.load(weight_path, map_location=device))
    return net.to(device).eval()


@torch.no_grad()
def predict(net, image, device='cpu'):
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image).convert('RGB')     # 휴대폰 사진 회전 정보 반영
    x = preprocess(image).unsqueeze(0).to(device)
    probs = torch.softmax(net(x), dim=1)[0].cpu()               # 출력 2개 -> softmax
    idx = int(probs.argmax())
    cls = IDX_TO_CLASS[idx]
    return {'class': cls, 'label_ko': NAMES_KO.get(cls, cls), 'confidence': float(probs[idx]),
            'probs': {IDX_TO_CLASS[i]: float(p) for i, p in enumerate(probs)}}


if __name__ == '__main__':
    net = load_model()
    for path in sys.argv[1:]:
        print(path, predict(net, path))
