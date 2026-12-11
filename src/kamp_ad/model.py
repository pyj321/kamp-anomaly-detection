"""PyTorch 오토인코더. 완료 기준: tests/test_model.py

docs/01_learning_path.md 2절 참고.
"""
from __future__ import annotations

import torch
from torch import nn


class DenseAutoencoder(nn.Module):
    """윈도를 한 줄로 펼쳐 압축했다가 복원하는 가장 단순한 오토인코더.

    - 입력 x: (batch, window, n_features) → 출력: 같은 모양
    - 구조 예: Flatten → Linear(window*n_features, hidden) → ReLU → Linear(hidden, latent)
               → Linear(latent, hidden) → ReLU → Linear(hidden, window*n_features) → 원래 모양으로
    - latent는 입력 차원보다 충분히 작게 (압축이 있어야 이상을 구분한다)
    """

    def __init__(self, window: int, n_features: int, hidden: int = 128, latent: int = 16) -> None:
        super().__init__()
        self.window = window
        self.n_features = n_features
        in_dim = window * n_features

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        z = self.encoder(x)
        out = self.decoder(z)
        return out.view(batch, self.window, self.n_features)


class LSTMAutoencoder(nn.Module):
    """(선택) 시간 순서를 직접 다루는 오토인코더. 단순 구조로 결과를 낸 뒤에 도전.

    - 인코더 LSTM이 윈도를 읽고, 마지막 은닉 상태를 요약 벡터로 쓴다
    - 디코더 LSTM이 그 벡터를 window 길이만큼 반복해 입력받아 시퀀스를 복원 → Linear로 n_features
    - KAMP 가이드북의 Keras 구조를 참고하되 PyTorch로 직접 옮긴다
    """

    def __init__(self, window: int, n_features: int, hidden: int = 64, latent: int = 16) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
