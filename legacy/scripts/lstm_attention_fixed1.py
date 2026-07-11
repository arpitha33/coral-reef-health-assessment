"""
Bi-LSTM + Soft Additive Attention -- coral health classification
CORRECTED VERSION -- fixes 3 issues found in the previous run:

1. VIDEO-LEVEL LEAKAGE: previous split was sequence-level (random), so
   sequences from the same source video landed in both train and val.
   Fixed: hand-assigned video -> split table below (VIDEO_SPLIT). No
   video appears in more than one split, and no test set existed before.

2. LABEL CIRCULARITY: X features are YOLO's own per-frame [one-hot
   class, confidence]. For coralvos_video75/79/8, Dead/Bleached labels
   were derived from *weak YOLOv8s supervision* (i.e. likely a majority
   vote over these same per-frame predictions) -- Healthy labels from
   those 3 videos are true CoralVOS ground truth, not circular.
   coralvos_video26 is fully weak-supervision derived.
   All override videos (14/22/88/25/29) and yt_* videos have labels
   from the source/owner, independent of X -- NOT circular.
   Fixed: every sequence is tagged circular=True/False. Test metrics
   are reported BOTH for the full test set AND with circular sequences
   excluded, so you can see genuine vs potentially-inflated performance.

3. NO TEST SET / VAL-SELECTION BIAS: previous run reported "best val
   accuracy" over 150 epochs -- that's optimistic by construction
   (argmax over a noisy 62-sample metric across many checkpoints).
   Fixed: val is used ONLY for checkpoint selection / early stopping.
   Test is evaluated EXACTLY ONCE at the end, using the best-val
   checkpoint. That single test number is the one to report.

Also fixes the "impossible metric" bug from before (Plain LSTM showing
100% accuracy with 0.0 Bleached F1 on the same set -- mathematically
inconsistent). This script computes accuracy and per-class F1 from the
exact same y_true/y_pred arrays in one call, every time, for both models.

REVERTED to pre-session-5 state: video8 restored as the Healthy TEST
anchor, and the 10 videos added this session (video35/120/27/21/24/
13/17/50, yt_healthy1, stock_healthy1) are removed from VIDEO_SPLIT.
Run this against lstm_dataset_expanded.json, not any _corrected_final
variant, to reproduce the original 82.50%/0.793 result.
"""

import json
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

torch.manual_seed(42)
np.random.seed(42)

CLASSES = ['Healthy', 'Bleached', 'Dead']
DEVICE = torch.device('cpu')

# ----------------------------------------------------------------------
# 1. VIDEO -> SPLIT ASSIGNMENT (hand-picked, not random -- 15 videos is
#    too few / too imbalanced for GroupShuffleSplit to be reliable).
#    Chosen so test set has independent, non-circular coverage of all
#    3 classes: video25 (Bleached override), video88 (Dead override),
#    video8 (original, gives Healthy + some circular Dead/Bleached).
# ----------------------------------------------------------------------
VIDEO_SPLIT = {
    # TEST -- untouched until final eval, exactly once.
    # One clean independent video per class: video107 anchors Bleached,
    # video88 anchors Dead, video8 gives Healthy (+ some circular remainder).
    'coralvos_video107': 'test',  # Bleached override, non-circular (33 seqs)
    'coralvos_video88':  'test',  # Dead override, non-circular (20 seqs)
    'coralvos_video8':   'test',  # original CoralVOS (Healthy=GT, Dead/Bleached=circular)

    # VAL -- used only for checkpoint selection. video25 gives a SECOND
    # independent Bleached source so val isn't blind to that class.
    'coralvos_video25': 'val',    # Bleached override, non-circular (26 seqs)
    'coralvos_video29': 'val',    # Healthy override, non-circular (22 seqs)
    'coralvos_video22': 'val',    # Dead override, non-circular (3 seqs)
    'yt_bleached_bleached3': 'val',  # (10 seqs)

    # TRAIN -- everything else
    'coralvos_video75': 'train',  # original CoralVOS (Healthy=GT, rest=circular)
    'coralvos_video79': 'train',  # original CoralVOS (Healthy=GT, rest=circular)
    'coralvos_video14': 'train',  # Dead override, non-circular (11 seqs)
    'coralvos_video26': 'train',  # fully circular (weak supervision, mixed) (2 seqs)
    'coralvos_video15': 'train',  # Bleached override, non-circular (30 seqs)
    'coralvos_video95_bleached': 'train',  # Bleached override, non-circular (5 seqs)
    'coralvos_video95_dead': 'train',      # Dead override, non-circular (3 seqs)
    'yt_bleached_bleached1': 'train',
    'yt_bleached_bleached2': 'train',
    'yt_dead_dead1': 'train',
    'yt_dead_dead2': 'train',
    'yt_dead_dead4': 'train',
}

# videos whose Dead/Bleached labels came from weak YOLOv8s supervision
# (i.e. plausibly derived from the same per-frame predictions in X)
CIRCULAR_PARTIAL = {'coralvos_video75', 'coralvos_video79', 'coralvos_video8'}  # Healthy=GT is fine
CIRCULAR_FULL = {'coralvos_video26'}  # every sequence from this video is circular


def is_circular(video, label):
    if video in CIRCULAR_FULL:
        return True
    if video in CIRCULAR_PARTIAL and label != 0:  # 0 = Healthy
        return True
    return False


# ----------------------------------------------------------------------
# 2. Load data, assign split + circular flag per sequence
# ----------------------------------------------------------------------
def load_dataset(path):
    data = json.load(open(path))
    X = np.array(data['X'], dtype=np.float32)          # (N, T, 4)
    y_raw = data['y']
    y = np.array([np.argmax(v) if isinstance(v, (list, tuple)) else int(v)
                  for v in y_raw], dtype=np.int64)
    meta = data['meta']
    T = X.shape[1]

    lengths = np.array([min(m['n_frames'], T) for m in meta], dtype=np.int64)
    videos = [m['video'] for m in meta]

    unknown = set(videos) - set(VIDEO_SPLIT.keys())
    if unknown:
        raise ValueError(f"Videos not in VIDEO_SPLIT, add them before running: {unknown}")

    splits = np.array([VIDEO_SPLIT[v] for v in videos])
    circular = np.array([is_circular(v, lbl) for v, lbl in zip(videos, y)])

    return X, y, lengths, videos, splits, circular


class SeqDataset(Dataset):
    def __init__(self, X, y, lengths):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.lengths[idx]


# ----------------------------------------------------------------------
# 3. Models
# ----------------------------------------------------------------------
class BiLSTMAttention(nn.Module):
    def __init__(self, n_features=4, hidden_dim=64, attn_dim=32, n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, batch_first=True,
                             bidirectional=True)
        self.attn_W = nn.Linear(hidden_dim * 2, attn_dim)
        self.attn_v = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x, lengths):
        B, T, _ = x.shape
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)

        mask = (torch.arange(T).unsqueeze(0).to(x.device) < lengths.unsqueeze(1))
        scores = self.attn_v(torch.tanh(self.attn_W(out))).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, float('-inf'))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)           # (B, T, 1)
        context = (out * weights).sum(dim=1)                           # (B, 2H)

        context = self.dropout(context)
        return self.fc(context), weights.squeeze(-1)


class PlainLSTM(nn.Module):
    """Baseline for Experiment 3 comparison -- unidirectional, no attention,
    uses the last valid hidden state."""
    def __init__(self, n_features=4, hidden_dim=64, n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h_last = h_n[-1]  # (B, H)
        return self.fc(self.dropout(h_last)), None


# ----------------------------------------------------------------------
# 4. Train / eval helpers
# ----------------------------------------------------------------------
def train_model(model, train_loader, val_loader, epochs=150, lr=1e-3, class_weights=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(weight=class_weights)

    best_val_acc = -1
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for xb, yb, lb in train_loader:
            opt.zero_grad()
            logits, _ = model(xb, lb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.size(0)
        train_acc = correct / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                logits, _ = model(xb, lb)
                val_correct += (logits.argmax(1) == yb).sum().item()
                val_total += yb.size(0)
        val_acc = val_correct / val_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 25 == 0:
            print(f"Epoch {epoch:3d} | Train: {train_acc:.4f} | Val: {val_acc:.4f}")

    model.load_state_dict(best_state)
    return model, best_val_acc


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for xb, yb, lb in loader:
        logits, _ = model(xb, lb)
        y_pred.extend(logits.argmax(1).tolist())
        y_true.extend(yb.tolist())
    return np.array(y_true), np.array(y_pred)


def report(y_true, y_pred, title):
    print(f"\n--- {title} ---")
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    target_names = [CLASSES[i] for i in present]
    print(classification_report(y_true, y_pred, labels=present,
                                 target_names=target_names, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred), labels =", target_names)
    print(confusion_matrix(y_true, y_pred, labels=present))
    return acc


# ----------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------
def main(dataset_path):
    X, y, lengths, videos, splits, circular = load_dataset(dataset_path)

    print("=== Split summary (by video, hand-assigned -- see VIDEO_SPLIT) ===")
    for s in ['train', 'val', 'test']:
        idx = np.where(splits == s)[0]
        vids = sorted(set(np.array(videos)[idx]))
        counts = np.bincount(y[idx], minlength=3)
        print(f"{s:5s}: n={len(idx):3d}  Healthy={counts[0]:3d} Bleached={counts[1]:3d} "
              f"Dead={counts[2]:3d}  videos={vids}")
        for c in [0, 1, 2]:
            if counts[c] == 0:
                print(f"  !! WARNING: {s} split has ZERO {CLASSES[c]} examples")

    train_idx = np.where(splits == 'train')[0]
    val_idx = np.where(splits == 'val')[0]
    test_idx = np.where(splits == 'test')[0]

    train_ds = SeqDataset(X[train_idx], y[train_idx], lengths[train_idx])
    val_ds = SeqDataset(X[val_idx], y[val_idx], lengths[val_idx])
    test_ds = SeqDataset(X[test_idx], y[test_idx], lengths[test_idx])

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # class weights from TRAIN only, to counter imbalance
    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    print(f"\nclass weights (train-derived): {class_weights.tolist()}")

    results = {}
    for name, ModelCls in [('BiLSTM+Attention', BiLSTMAttention), ('Plain LSTM', PlainLSTM)]:
        print(f"\n{'='*60}\nTraining: {name}\n{'='*60}")
        torch.manual_seed(42)
        model = ModelCls().to(DEVICE)
        model, best_val_acc = train_model(model, train_loader, val_loader,
                                           epochs=150, class_weights=class_weights)
        print(f"Best val acc (checkpoint selection only, NOT the reported metric): {best_val_acc:.4f}")

        y_true, y_pred = evaluate(model, test_loader)
        test_acc = report(y_true, y_pred, f"{name} -- FULL TEST SET (n={len(y_true)})")

        # non-circular subset of test
        test_circular = circular[test_idx]
        if test_circular.any() and (~test_circular).any():
            clean_mask = ~test_circular
            report(y_true[clean_mask], y_pred[clean_mask],
                   f"{name} -- TEST SET, circular-label sequences EXCLUDED (n={clean_mask.sum()})")
        elif test_circular.all():
            print(f"\n(all test sequences for {name} are flagged circular -- no clean subset to show)")
        else:
            print(f"\n(no circular sequences in test set for {name} -- full set already clean)")

        results[name] = {'test_acc': test_acc, 'y_true': y_true, 'y_pred': y_pred}

    print(f"\n{'='*60}\nEXPERIMENT 3 -- Plain LSTM vs BiLSTM+Attention (TEST SET, computed once)\n{'='*60}")
    for name in results:
        yt, yp = results[name]['y_true'], results[name]['y_pred']
        f1s = classification_report(yt, yp, labels=[0, 1, 2], target_names=CLASSES,
                                     output_dict=True, zero_division=0)
        print(f"{name:20s} acc={results[name]['test_acc']:.4f}  "
              f"Healthy_F1={f1s['Healthy']['f1-score']:.4f}  "
              f"Bleached_F1={f1s['Bleached']['f1-score']:.4f}  "
              f"Dead_F1={f1s['Dead']['f1-score']:.4f}")


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_expanded.json'
    main(path)
