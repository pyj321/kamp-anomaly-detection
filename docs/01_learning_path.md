# PyTorch 학습 순서

처음 PyTorch로 모델을 학습시키는 기준. 하루 저녁(3~4시간)이면 기본은 충분하다.

## 1. 공식 튜토리얼 "Learn the Basics"

https://pytorch.org/tutorials/beginner/basics/intro.html

| 단원 | 핵심 | 이 프로젝트에서 쓰는 곳 |
|---|---|---|
| Tensors | 텐서 만들기, 모양(shape), 디바이스 이동 `.to(device)` | 윈도 배열 → 텐서 |
| Datasets & DataLoaders | `Dataset`의 `__len__`·`__getitem__`, `DataLoader`의 배치·셔플 | `src/kamp_ad/dataset.py` |
| Build the Neural Network | `nn.Module`, `__init__`에서 층 정의, `forward` | `src/kamp_ad/model.py` |
| Automatic Differentiation | `loss.backward()`, `requires_grad` | 학습 루프 |
| Optimization Loop | `zero_grad → forward → loss → backward → step`, `train()`/`eval()` 모드 | `src/kamp_ad/train.py` |
| Save & Load | `state_dict` 저장·불러오기 | 가장 좋았던 모델 저장 |

튜토리얼은 이미지 분류(FashionMNIST)지만 흐름은 같다. 바뀌는 건 세 가지뿐이다: 입력은 센서 윈도, 정답은 입력 자기 자신(복원), 손실은 MSE.

## 2. 오토인코더 한 장 요약

- 입력을 작은 차원(latent)으로 압축했다가 다시 복원하도록 학습한다
- 정상만 학습하면 정상은 잘 복원하고, 처음 보는 패턴(이상)은 복원 오차가 커진다
- 복원 오차 = 이상 점수. 임계값을 넘으면 이상
- 가장 단순한 구조: (window × 센서 수)를 한 줄로 펼침 → Linear → ReLU → Linear(latent) → Linear → ReLU → Linear → 원래 모양으로
- LSTM 오토인코더는 시간 순서를 직접 다룬다. 단순 구조로 결과를 먼저 낸 뒤, 여유가 있을 때

## 3. 맥(애플 실리콘)에서

- `torch.backends.mps.is_available()`가 True면 GPU 가속(MPS)을 쓸 수 있다. `config.get_device()`가 알아서 고른다
- 일부 연산이 MPS에서 안 되면 cpu로 바꾼다. 이 규모는 CPU로도 몇 분이면 된다
- 참고: https://pytorch.org/docs/stable/notes/mps.html

## 4. 스스로 답해 볼 질문 (보고서에도 들어간다)

1. 왜 정상 데이터로만 학습했나?
2. 왜 시간순으로 나눴나? 섞으면 무슨 일이 생기나?
3. 정규화 통계를 왜 학습 구간에서만 구했나?
4. 윈도 길이는 왜 그 값인가?
5. 임계값은 어디서, 어떤 기준으로 정했나?
6. 왜 정확도 대신 PR-AUC를 봤나?
7. 오토인코더가 기준 모델보다 나았나? 아니라면 왜?
8. 품질 처리를 하니 무엇이 달라졌나?
