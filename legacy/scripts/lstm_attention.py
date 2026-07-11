"""
Step 5: Bi-LSTM + Attention — updated with:
- Confidence as input feature (4 features per timestep)
- Focal loss for Bleached class imbalance
- 150 epochs with cosine annealing
- seq_len=50
- Prints Exp 3 comparison table vs plain LSTM
Run: python lstm_attention.py
"""

import os, json, numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter

DATASET_PATH  = os.path.expanduser("~/coral_project/tracking/lstm_dataset_expanded.json")
MODEL_OUT     = os.path.expanduser("~/coral_project/model/lstm_attention.pt")
PLAIN_RESULTS = os.path.expanduser("~/coral_project/lstm_results/lstm_plain_results.json")
RESULTS_DIR   = os.path.expanduser("~/coral_project/lstm_results")
os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASSES    = {0: "Healthy", 1: "Bleached", 2: "Dead"}
N_CLASSES  = 3
N_FEATURES = 4
SEQ_LEN    = 50
EPOCHS     = 150
LR         = 1e-3
BATCH      = 16
HIDDEN     = 128
N_LAYERS   = 2
DROPOUT    = 0.3
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ── FOCAL LOSS ────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        pt   = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce
        return loss.mean()

# ── DATASET ───────────────────────────────────────────────────────────────────
class CoralDataset(Dataset):
    def __init__(self, X, y):
        arr = np.array(X, dtype=np.float32)
        if arr.shape[1] < SEQ_LEN:
            pad = np.zeros((arr.shape[0], SEQ_LEN - arr.shape[1], N_FEATURES), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        else:
            arr = arr[:, :SEQ_LEN, :]
        self.X = torch.tensor(arr)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

# ── ATTENTION ─────────────────────────────────────────────────────────────────
class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out).squeeze(-1)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        context = (lstm_out * weights).sum(dim=1)
        return context, weights.squeeze(-1)

# ── MODEL ─────────────────────────────────────────────────────────────────────
class BiLSTMAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.bilstm = nn.LSTM(N_FEATURES, HIDDEN, N_LAYERS,
                              batch_first=True, bidirectional=True,
                              dropout=DROPOUT if N_LAYERS > 1 else 0.0)
        self.attention = TemporalAttention(HIDDEN * 2)
        self.dropout   = nn.Dropout(DROPOUT)
        self.fc        = nn.Linear(HIDDEN * 2, N_CLASSES)

    def forward(self, x, return_attn=False):
        out, _ = self.bilstm(x)
        ctx, attn_w = self.attention(out)
        logits = self.fc(self.dropout(ctx))
        return (logits, attn_w) if return_attn else logits

# ── TRAIN / EVAL ──────────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion, train=True):
    model.train() if train else model.eval()
    total_loss = correct = total = 0
    all_preds = []; all_labels = []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            if train: optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(y_b)
            preds = out.argmax(1)
            correct += (preds == y_b).sum().item()
            total += len(y_b)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_b.cpu().numpy())
    return total_loss/total, correct/total, all_preds, all_labels

# ── EXP 3 COMPARISON ─────────────────────────────────────────────────────────
def print_comparison(attn_report, attn_acc):
    if not os.path.exists(PLAIN_RESULTS):
        print("\n(Plain LSTM results not found — run lstm_plain.py first)")
        return
    with open(PLAIN_RESULTS) as f:
        plain = json.load(f)
    p_acc = plain["best_val_acc"]
    p_rep = plain["classification_report"]

    print("\n══════════════════════════════════════════════════════════")
    print("EXPERIMENT 3 — Plain LSTM vs Bi-LSTM + Attention")
    print("══════════════════════════════════════════════════════════")
    print(f"{'Metric':<20} {'Plain LSTM':>12} {'BiLSTM+Attn':>13} {'Δ':>8}")
    print("-" * 56)
    print(f"{'Overall Acc':<20} {p_acc:>12.4f} {attn_acc:>13.4f} {attn_acc-p_acc:>+8.4f}")
    for cls in ["Healthy", "Bleached", "Dead"]:
        pf = p_rep.get(cls, {}).get("f1-score", 0)
        af = attn_report.get(cls, {}).get("f1-score", 0)
        print(f"  {cls} F1{'':<13} {pf:>12.4f} {af:>13.4f} {af-pf:>+8.4f}")

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print("\n=== Bi-LSTM + Attention Training ===\n")
    with open(DATASET_PATH) as f: data = json.load(f)
    X, y = data["X"], data["y"]
    print(f"Sequences: {len(X)}, features per step: {data.get('n_features', 4)}")

    if len(X) < 10:
        print("ERROR: Not enough sequences. Run run_tracking.py first.")
        return

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=None)
    print(f"Train: {len(X_tr)}, Val: {len(X_val)}")

    tr_dl = DataLoader(CoralDataset(X_tr, y_tr), BATCH, shuffle=True)
    vl_dl = DataLoader(CoralDataset(X_val, y_val), BATCH, shuffle=False)

    counts  = Counter(y_tr)
    total   = sum(counts.values())
    weights = torch.tensor(
        [total / (N_CLASSES * counts.get(i, 1)) for i in range(N_CLASSES)],
        dtype=torch.float32).to(DEVICE)

    model     = BiLSTMAttention().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = FocalLoss(alpha=weights, gamma=2.0)

    best_acc = 0; history = []
    print(f"\nTraining {EPOCHS} epochs...\n")

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, tr_dl, optimizer, criterion, train=True)
        vl_loss, vl_acc, _, _ = run_epoch(model, vl_dl, optimizer, criterion, train=False)
        scheduler.step()
        history.append({"epoch": epoch, "tr_acc": tr_acc, "vl_acc": vl_acc})
        if epoch % 25 == 0:
            print(f"Epoch {epoch:3d} | Train: {tr_acc:.4f} | Val: {vl_acc:.4f}")
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save(model.state_dict(), MODEL_OUT)

    model.load_state_dict(torch.load(MODEL_OUT))
    _, _, preds, labels = run_epoch(model, vl_dl, optimizer, criterion, train=False)
    report = classification_report(labels, preds,
                labels=list(range(N_CLASSES)), target_names=[CLASSES[i] for i in range(N_CLASSES)], output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds).tolist()

    print(f"\n=== Bi-LSTM + Attention Results ===")
    print(f"Best Val Accuracy: {best_acc:.4f}")
    print(classification_report(labels, preds, labels=list(range(N_CLASSES)), target_names=[CLASSES[i] for i in range(N_CLASSES)], zero_division=0))
    print(f"Confusion Matrix:\n{np.array(cm)}")

    print_comparison(report, best_acc)

    results = {"model": "BiLSTM_Attention", "best_val_acc": best_acc,
               "classification_report": report, "confusion_matrix": cm, "history": history}
    with open(os.path.join(RESULTS_DIR, "lstm_attention_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Model → {MODEL_OUT}")

if __name__ == "__main__":
    main()
