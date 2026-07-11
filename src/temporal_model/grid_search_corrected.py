"""
grid_search_corrected.py
Fair hyperparameter grid on the corrected dataset -- hidden_dim x loss_type,
selected via VAL macro-F1 (not accuracy, and never test). Test touched
exactly once, on the winning config only.
"""
import json, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score

sys.path.insert(0, '.')
from lstm_attention_fixed import (
    load_dataset, SeqDataset, BiLSTMAttention, PlainLSTM, CLASSES, DEVICE
)

torch.manual_seed(42)
np.random.seed(42)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def train_one(model, train_loader, val_loader, crit, epochs=150, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_f1 = -1
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, lb in train_loader:
            opt.zero_grad()
            logits, _ = model(xb, lb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                logits, _ = model(xb, lb)
                yp.extend(logits.argmax(1).tolist())
                yt.extend(yb.tolist())
        val_f1 = f1_score(yt, yp, labels=[0, 1, 2], average='macro', zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_val_f1


def main(dataset_path):
    X, y, lengths, videos, splits, circular = load_dataset(dataset_path)
    train_idx = np.where(splits == 'train')[0]
    val_idx = np.where(splits == 'val')[0]
    test_idx = np.where(splits == 'test')[0]

    train_ds = SeqDataset(X[train_idx], y[train_idx], lengths[train_idx])
    val_ds = SeqDataset(X[val_idx], y[val_idx], lengths[val_idx])
    test_ds = SeqDataset(X[test_idx], y[test_idx], lengths[test_idx])
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32)

    grid_results = []
    for hidden_dim in [64, 96]:
        for loss_type in ['weighted_ce', 'focal']:
            print(f"\n--- hidden={hidden_dim}, loss={loss_type} ---")
            torch.manual_seed(42)
            model = BiLSTMAttention(hidden_dim=hidden_dim).to(DEVICE)
            crit = (nn.CrossEntropyLoss(weight=class_weights) if loss_type == 'weighted_ce'
                    else FocalLoss(weight=class_weights))
            model, val_f1 = train_one(model, train_loader, val_loader, crit)
            print(f"  val macro-F1: {val_f1:.4f}")
            grid_results.append((hidden_dim, loss_type, val_f1, model))

    best = max(grid_results, key=lambda r: r[2])
    print(f"\n=== WINNER: hidden={best[0]}, loss={best[1]}, val macro-F1={best[2]:.4f} ===")

    model = best[3]
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for xb, yb, lb in test_loader:
            logits, _ = model(xb, lb)
            yp.extend(logits.argmax(1).tolist())
            yt.extend(yb.tolist())
    print(f"\n=== FINAL TEST (touched once, winning config only) ===")
    print(f"Accuracy: {accuracy_score(yt, yp):.4f}")
    print(classification_report(yt, yp, labels=[0,1,2], target_names=CLASSES, zero_division=0))
    torch.save(model.state_dict(), 'lstm_attention_final_v2.pt')
    print("Saved -> lstm_attention_final_v2.pt")


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_corrected_final_v2.json'
    main(path)
