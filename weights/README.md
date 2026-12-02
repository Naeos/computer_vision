# weights/

학습된 모델 가중치를 두는 폴더입니다. `.pth` 파일은 용량 때문에 Git에 올리지 않습니다.

- 파일 이름: `best_model.pth` (다르면 `config.yaml`의 `model.weights`를 수정)
- 형식: `torch.save(model.state_dict(), "best_model.pth")` 권장
- 파일이 없으면 앱은 더미 모델로 실행되고 화면 상단에 경고가 뜹니다.
