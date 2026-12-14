#!/usr/bin/env python3
# =============================================================================
# scripts/train_behavior_model.py — Генерация синтетических кинематико-скелетных
# последовательностей и обучение PyTorch-классификатора BehaviorSequenceNet
# Классы: 0=walking, 1=standing, 2=running, 3=fallen, 4=fighting, 5=erratic
# =============================================================================

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

# Признаки на каждом шаге (8 признаков):
# [norm_speed, accel, aspect_ratio, torso_tilt_norm, hands_up, arms_ext, dir_turn, proximity_min]
BEHAVIOR_CLASSES = ["walking", "standing", "running", "fallen", "fighting", "erratic"]


class BehaviorSequenceNet(nn.Module):
    """Обучаемая GRU-сеть для классификации поведения по окну из T кадров."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 48, num_classes: int = 6):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def generate_dataset(samples_per_class: int = 450, seq_len: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    for cls_idx, cls_name in enumerate(BEHAVIOR_CLASSES):
        for _ in range(samples_per_class):
            seq = np.zeros((seq_len, 8), dtype=np.float32)

            if cls_name == "walking":
                spd = rng.uniform(0.25, 1.05)
                seq[:, 0] = np.clip(spd + rng.normal(0, 0.08, seq_len), 0.15, 1.35)
                seq[:, 1] = rng.normal(0, 0.08, seq_len)
                seq[:, 2] = np.clip(rng.uniform(0.30, 0.55) + rng.normal(0, 0.03, seq_len), 0.2, 0.8)
                seq[:, 3] = np.clip(rng.uniform(0.05, 0.25) + rng.normal(0, 0.05, seq_len), 0.0, 0.45)
                seq[:, 4] = 0.0
                seq[:, 5] = (rng.random(seq_len) < 0.08).astype(np.float32)
                seq[:, 6] = (rng.random(seq_len) < 0.05).astype(np.float32)
                seq[:, 7] = rng.uniform(0.4, 2.0, seq_len)

            elif cls_name == "standing":
                seq[:, 0] = np.clip(rng.normal(0.03, 0.03, seq_len), 0.0, 0.14)
                seq[:, 1] = rng.normal(0, 0.03, seq_len)
                seq[:, 2] = np.clip(rng.uniform(0.28, 0.55) + rng.normal(0, 0.02, seq_len), 0.2, 0.75)
                seq[:, 3] = np.clip(rng.uniform(0.02, 0.18) + rng.normal(0, 0.04, seq_len), 0.0, 0.35)
                seq[:, 4] = 0.0
                seq[:, 5] = 0.0
                seq[:, 6] = 0.0
                seq[:, 7] = rng.uniform(0.5, 2.0, seq_len)

            elif cls_name == "running":
                spd = rng.uniform(1.65, 3.2)
                seq[:, 0] = np.clip(spd + rng.normal(0, 0.18, seq_len), 1.45, 3.8)
                seq[:, 1] = rng.normal(0.15, 0.20, seq_len)
                seq[:, 2] = np.clip(rng.uniform(0.35, 0.68) + rng.normal(0, 0.04, seq_len), 0.25, 0.9)
                seq[:, 3] = np.clip(rng.uniform(0.15, 0.40) + rng.normal(0, 0.06, seq_len), 0.05, 0.55)
                seq[:, 4] = (rng.random(seq_len) < 0.1).astype(np.float32)
                seq[:, 5] = (rng.random(seq_len) < 0.35).astype(np.float32)
                seq[:, 6] = (rng.random(seq_len) < 0.08).astype(np.float32)
                seq[:, 7] = rng.uniform(0.4, 2.0, seq_len)

            elif cls_name == "fallen":
                # Переход или удержание горизонтального тела
                seq[:, 0] = np.clip(rng.normal(0.06, 0.05, seq_len), 0.0, 0.22)
                seq[:, 1] = rng.normal(-0.1, 0.15, seq_len)
                seq[:, 2] = np.clip(rng.uniform(1.35, 2.6) + rng.normal(0, 0.12, seq_len), 1.15, 3.2)
                seq[:, 3] = np.clip(rng.uniform(0.65, 0.98) + rng.normal(0, 0.06, seq_len), 0.55, 1.0)
                seq[:, 4] = (rng.random(seq_len) < 0.15).astype(np.float32)
                seq[:, 5] = (rng.random(seq_len) < 0.4).astype(np.float32)
                seq[:, 6] = 0.0
                seq[:, 7] = rng.uniform(0.3, 2.0, seq_len)

            elif cls_name == "fighting":
                # Близкий контакт + активные руки + скачки скорости и развороты
                seq[:, 0] = np.clip(rng.uniform(0.35, 1.45) + rng.normal(0, 0.25, seq_len), 0.15, 2.2)
                seq[:, 1] = rng.normal(0.0, 0.35, seq_len)
                seq[:, 2] = np.clip(rng.uniform(0.45, 0.85) + rng.normal(0, 0.08, seq_len), 0.3, 1.1)
                seq[:, 3] = np.clip(rng.uniform(0.15, 0.48) + rng.normal(0, 0.08, seq_len), 0.05, 0.65)
                seq[:, 4] = (rng.random(seq_len) < 0.55).astype(np.float32)
                seq[:, 5] = (rng.random(seq_len) < 0.80).astype(np.float32)
                seq[:, 6] = (rng.random(seq_len) < 0.45).astype(np.float32)
                seq[:, 7] = np.clip(rng.uniform(0.15, 0.65) + rng.normal(0, 0.08, seq_len), 0.05, 0.85)

            elif cls_name == "erratic":
                # Частые резкие развороты и рваная скорость на дистанции от других
                seq[:, 0] = np.clip(rng.uniform(0.40, 1.40) + rng.normal(0, 0.28, seq_len), 0.1, 2.0)
                seq[:, 1] = rng.normal(0.0, 0.32, seq_len)
                seq[:, 2] = np.clip(rng.uniform(0.32, 0.58) + rng.normal(0, 0.04, seq_len), 0.25, 0.8)
                seq[:, 3] = np.clip(rng.uniform(0.10, 0.35) + rng.normal(0, 0.05, seq_len), 0.0, 0.5)
                seq[:, 4] = (rng.random(seq_len) < 0.15).astype(np.float32)
                seq[:, 5] = (rng.random(seq_len) < 0.20).astype(np.float32)
                seq[:, 6] = (rng.random(seq_len) < 0.65).astype(np.float32)
                seq[:, 7] = rng.uniform(0.95, 2.2, seq_len)

            X_list.append(seq)
            y_list.append(cls_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def train():
    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "behavior_net.pt")

    X, y = generate_dataset(samples_per_class=500, seq_len=12)
    split = int(len(X) * 0.85)
    train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split]))
    val_X, val_y = torch.from_numpy(X[split:]), torch.from_numpy(y[split:])

    loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BehaviorSequenceNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    for epoch in range(1, 26):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(val_X.to(device)).argmax(dim=1).cpu()
        acc = float((preds == val_y).float().mean().item()) * 100.0

    torch.save({"state_dict": model.cpu().state_dict(), "classes": BEHAVIOR_CLASSES, "val_acc": acc}, out_path)
    print(f"[Train] BehaviorSequenceNet обучена: val_acc={acc:.2f}% -> {out_path}")


if __name__ == "__main__":
    train()
