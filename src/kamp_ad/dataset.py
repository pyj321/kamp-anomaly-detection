"""윈도 배열을 PyTorch Dataset으로. 완료 기준: tests/test_windows.py의 Dataset 테스트"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """X: (윈도 수, window, 센서 수), y: (윈도 수,) 또는 None

    - __len__: 윈도 수
    - __getitem__(i): y가 None이면 x 하나, 있으면 (x, y)
      x는 torch.float32 텐서 (window, 센서 수), y는 torch.float32 스칼라
    - 힌트: __init__에서 torch.as_tensor(X, dtype=torch.float32)로 한 번에 바꿔 두면 빠르다
    """

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None) -> None:
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]
