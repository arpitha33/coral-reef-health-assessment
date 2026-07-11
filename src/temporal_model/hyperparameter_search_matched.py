"""
hyperparameter_search_matched.py
Reproduces the ORIGINAL grid methodology: epoch-level checkpointing on
val ACCURACY (matching lstm_attention_fixed.py's train_model), outer
config selection across the 4 grid cells on val MACRO-F1. This is what
actually produced 82.50%/0.793 -- grid_search_corrected.py (written
earlier today) checkpointed on val macro-F1 every epoch instead, which
is a different, stricter criterion and landed on 77.50% for the same
config/data/seed.
"""
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.path.insert(0, '.')
from lstm_attention_fixed import load_dataset, SeqDataset, BiLSTMAttention, PlainLSTM, CLASSES, DEVICE


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight; self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def train_one(seed, hidden_dim, loss_type, ModelCls, train_loader, val_loader, class_weights, epochs=150):
    torch.manual_seed(seed)
    model = ModelCls(hidden_dim=hidden_dim).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights) if loss_type == 'weighted_ce' else FocalLoss(weight=class_weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_acc, best_state, best_val_f1_at_best_acc = -1, None, -1
    for _ in range(epochs):
        model.train()
        for xb, yb, lb in train_loader:
            opt.zero_grad()
            logits, _ = model(xb, lb)
            loss = crit(logits, yb)
            loss.backward(); opt.step()

        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                logits, _ = model(xb, lb)
                yp.extend(logits.argmax(1).tolist()); yt.extend(yb.tolist())
        val_acc = accuracy_score(yt, yp)
        val_f1 = f1_score(yt, yp, labels=[0, 1, 2], average='macro', zero_division=0)

        # checkpoint on ACCURACY (matches lstm_attention_fixed.py's train_model)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_f1_at_best_acc = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_val_acc, best_val_f1_at_best_acc


def run_search(name, ModelCls, train_loader, val_loader, test_loader, class_weights, seed=42):
    print(f"\n{'='*70}\nHyperparameter search: {name}\n{'='*70}")
    configs = [(64, 'weighted_ce'), (64, 'focal'), (96, 'weighted_ce'), (96, 'focal')]
    grid = []
    for hidden_dim, loss_type in configs:
        model, val_acc, val_f1 = train_one(seed, hidden_dim, loss_type, ModelCls,
                                            train_loader, val_loader, class_weights)
        print(f"  {{'hidden_dim': {hidden_dim}, 'loss_type': '{loss_type}'}}  "
              f"->  val_acc={val_acc:.4f}  val_macroF1={val_f1:.4f}")
        grid.append((hidden_dim, loss_type, val_acc, val_f1, model))

    # outer selection: val macro-F1 (matches documented methodology)
    best = max(grid, key=lambda r: r[3])
    print(f"  -> BEST for {name}: {{'hidden_dim': {best[0]}, 'loss_type': '{best[1]}'}} "
          f"(val_acc={best[2]:.4f}, val_macroF1={best[3]:.4f})")

    model = best[4]
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for xb, yb, lb in test_loader:
            logits, _ = model(xb, lb)
            yp.extend(logits.argmax(1).tolist()); yt.extend(yb.tolist())
    acc = accuracy_score(yt, yp)
    print(f"--- {name} -- TEST SET (best config: {{'hidden_dim': {best[0]}, 'loss_type': '{best[1]}'}}) ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(yt, yp, labels=[0, 1, 2], target_names=CLASSES, zero_division=0))
    return acc, yt, yp


def main(dataset_path):
    X, y, lengths, videos, splits, circular = load_dataset(dataset_path)
    train_idx, val_idx, test_idx = [np.where(splits == s)[0] for s in ('train', 'val', 'test')]

    print("=== Split summary ===")
    for s, idx in [('train', train_idx), ('val', val_idx), ('test', test_idx)]:
        counts = np.bincount(y[idx], minlength=3)
        print(f"{s:5s}: n={len(idx):3d}  Healthy={counts[0]:3d} Bleached={counts[1]:3d} Dead={counts[2]:3d}")

    train_ds = SeqDataset(X[train_idx], y[train_idx], lengths[train_idx])
    val_ds   = SeqDataset(X[val_idx], y[val_idx], lengths[val_idx])
    test_ds  = SeqDataset(X[test_idx], y[test_idx], lengths[test_idx])
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=32, shuffle=False)

    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    print(f"class weights (train-derived): {class_weights.tolist()}")

    run_search('BiLSTM+Attention', BiLSTMAttention, train_loader, val_loader, test_loader, class_weights)
    run_search('Plain LSTM', PlainLSTM, train_loader, val_loader, test_loader, class_weights)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_expanded.json')
