"""오토인코더 학습 루프. 완료 기준: tests/test_train.py"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


def _batch_x(batch, device: str) -> torch.Tensor:
    """배치가 (x, y)면 x만, x 하나면 그대로. device로 옮겨서 반환."""
    x = batch[0] if isinstance(batch, (list, tuple)) else batch
    return x.to(device)


def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 5,
    device: str = "cpu",
    save_path: Path | None = None,
) -> dict:
    """정상 윈도로 복원 학습. 손실은 MSE(입력 vs 복원).

    매 epoch
      1) model.train() → 배치마다 zero_grad → 복원 → loss → backward → step
      2) model.eval() + torch.no_grad() → val_loader 평균 손실
      3) val 손실이 지금까지 가장 좋으면 state_dict를 보관 (save_path가 있으면 파일로도 저장)
      4) patience번 연속으로 나아지지 않으면 멈춤 (조기 종료)
    끝나면 가장 좋았던 가중치를 model에 다시 넣는다.

    배치 모양: Dataset이 y 없이 만들어졌으면 x 하나, 있으면 (x, y). x만 쓴다.
    반환: {"train_loss": [...], "val_loss": [...], "best_epoch": int}  (epoch별 평균 손실)
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history: dict = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    for epoch in range(epochs):
        # 1) 학습: 배치마다 zero_grad → 복원 → loss → backward → step
        model.train()
        running, n = 0.0, 0
        for batch in train_loader:
            x = _batch_x(batch, device)
            optimizer.zero_grad()
            recon = model(x)
            loss = loss_fn(recon, x)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            n += x.size(0)
        history["train_loss"].append(running / n)

        # 2) 검증: 그래디언트 없이 평균 손실만
        model.eval()
        running, n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x = _batch_x(batch, device)
                recon = model(x)
                loss = loss_fn(recon, x)
                running += loss.item() * x.size(0)
                n += x.size(0)
        val_loss = running / n
        history["val_loss"].append(val_loss)

        # 3) 가장 좋았던 가중치 보관, 4) 조기 종료
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            if save_path is not None:
                torch.save(best_state, save_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return history
