"""
lstm_final_demo.py

Final script for the IEEE demo/presentation number. Adds three legitimate
improvements on top of lstm_attention_fixed.py's fixed video split:

  1. Focal loss option (targets hard/ambiguous examples -- specifically
     aimed at the Dead<->Bleached confusion seen in the last run)
  2. A small hyperparameter search (hidden_dim x loss_type), run with the
     IDENTICAL grid and budget for BOTH models -- BiLSTM+Attention does
     not get special treatment Plain LSTM doesn't also get. That would
     bias the comparison, not improve it.
  3. Early stopping (patience on val accuracy) instead of a fixed 150
     epochs regardless of convergence.

Selection is done on the VALIDATION set only. Each model's chosen best
config is then evaluated on the held-out TEST set exactly once. No
re-running to chase a better test number -- whatever comes out is what
gets reported.
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

torch.manual_seed(42)
np.random.seed(42)

CLASSES = ['Healthy', 'Bleached', 'Dead']
DEVICE = torch.device('cpu')

VIDEO_SPLIT = {
    'coralvos_video107': 'test', 'coralvos_video88': 'test', 'coralvos_video8': 'test',
    'coralvos_video25': 'val', 'coralvos_video29': 'val', 'coralvos_video22': 'val',
    'yt_bleached_bleached3': 'val',
    'coralvos_video75': 'train', 'coralvos_video79': 'train', 'coralvos_video14': 'train',
    'coralvos_video26': 'train', 'coralvos_video15': 'train',
    'coralvos_video95_bleached': 'train', 'coralvos_video95_dead': 'train',
    'yt_bleached_bleached1': 'train', 'yt_bleached_bleached2': 'train',
    'yt_dead_dead1': 'train', 'yt_dead_dead2': 'train', 'yt_dead_dead4': 'train',
}
CIRCULAR_PARTIAL = {'coralvos_video75', 'coralvos_video79', 'coralvos_video8'}
CIRCULAR_FULL = {'coralvos_video26'}


def is_circular(video, label):
    if video in CIRCULAR_FULL:
        return True
    if video in CIRCULAR_PARTIAL and label != 0:
        return True
    return False


def load_dataset(path):
    data = json.load(open(path))
    X = np.array(data['X'], dtype=np.float32)
    y = np.array([np.argmax(v) if isinstance(v, (list, tuple)) else int(v) for v in data['y']],
                 dtype=np.int64)
    meta = data['meta']
    T = X.shape[1]
    lengths = np.array([min(m['n_frames'], T) for m in meta], dtype=np.int64)
    videos = [m['video'] for m in meta]
    unknown = set(videos) - set(VIDEO_SPLIT.keys())
    if unknown:
        raise ValueError(f"Videos not in VIDEO_SPLIT: {unknown}")
    splits = np.array([VIDEO_SPLIT[v] for v in videos])
    circular = np.array([is_circular(v, lbl) for v, lbl in zip(videos, y)])
    return X, y, lengths, np.array(videos), splits, circular


class SeqDataset(Dataset):
    def __init__(self, X, y, lengths):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.lengths[idx]


class FocalLoss(nn.Module):
    """Down-weights easy examples, focuses gradient on hard/ambiguous
    ones -- aimed at the Dead<->Bleached confusion pattern."""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class BiLSTMAttention(nn.Module):
    def __init__(self, n_features=4, hidden_dim=64, attn_dim=32, n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_W = nn.Linear(hidden_dim * 2, attn_dim)
        self.attn_v = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x, lengths):
        B, T, _ = x.shape
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        mask = (torch.arange(T).unsqueeze(0).to(x.device) < lengths.unsqueeze(1))
        scores = self.attn_v(torch.tanh(self.attn_W(out))).squeeze(-1)
        scores = scores.masked_fill(~mask, float('-inf'))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = self.dropout((out * weights).sum(dim=1))
        return self.fc(context), weights.squeeze(-1)


class PlainLSTM(nn.Module):
    def __init__(self, n_features=4, hidden_dim=64, n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return self.fc(self.dropout(h_n[-1])), None


def train_model(model, train_loader, val_loader, class_weights, loss_type='weighted_ce',
                 epochs=150, lr=5e-4, patience=30):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=15, min_lr=1e-5)
    crit = FocalLoss(alpha=class_weights, gamma=2.0) if loss_type == 'focal' else nn.CrossEntropyLoss(weight=class_weights)

    best_val_acc = -1
    best_val_macro_f1 = -1
    best_state = None
    epochs_since_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, lb in train_loader:
            opt.zero_grad()
            logits, _ = model(xb, lb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                logits, _ = model(xb, lb)
                y_pred.extend(logits.argmax(1).tolist())
                y_true.extend(yb.tolist())
        val_acc = accuracy_score(y_true, y_pred)
        rep = classification_report(y_true, y_pred, labels=[0, 1, 2], output_dict=True, zero_division=0)
        val_macro_f1 = rep['macro avg']['f1-score']
        scheduler.step(val_acc)

        # select on macro F1 (fairer than accuracy given class imbalance),
        # break ties with accuracy
        improved = (val_macro_f1 > best_val_macro_f1) or \
                   (val_macro_f1 == best_val_macro_f1 and val_acc > best_val_acc)
        if improved:
            best_val_acc = val_acc
            best_val_macro_f1 = val_macro_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if epochs_since_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_acc, best_val_macro_f1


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
    print(classification_report(y_true, y_pred, labels=present,
                                 target_names=[CLASSES[i] for i in present], zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))
    return acc


def grid_search(ModelCls, name, train_ds, val_ds, class_weights):
    """Same grid, same budget, for whichever model is passed in -- this
    is what keeps the comparison fair."""
    grid = [
        {'hidden_dim': 64, 'loss_type': 'weighted_ce'},
        {'hidden_dim': 64, 'loss_type': 'focal'},
        {'hidden_dim': 96, 'loss_type': 'weighted_ce'},
        {'hidden_dim': 96, 'loss_type': 'focal'},
    ]
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    best_overall = None
    print(f"\n{'='*70}\nHyperparameter search: {name}\n{'='*70}")
    for cfg in grid:
        torch.manual_seed(42)
        model = ModelCls(hidden_dim=cfg['hidden_dim']).to(DEVICE)
        model, val_acc, val_macro_f1 = train_model(
            model, train_loader, val_loader, class_weights,
            loss_type=cfg['loss_type'], epochs=150, patience=30)
        print(f"  {cfg}  ->  val_acc={val_acc:.4f}  val_macroF1={val_macro_f1:.4f}")
        if best_overall is None or val_macro_f1 > best_overall['val_macro_f1']:
            best_overall = {'cfg': cfg, 'model': model, 'val_acc': val_acc, 'val_macro_f1': val_macro_f1}

    print(f"  -> BEST for {name}: {best_overall['cfg']} "
          f"(val_acc={best_overall['val_acc']:.4f}, val_macroF1={best_overall['val_macro_f1']:.4f})")
    return best_overall


def main(dataset_path):
    X, y, lengths, videos, splits, circular = load_dataset(dataset_path)

    print("=== Split summary ===")
    for s in ['train', 'val', 'test']:
        idx = np.where(splits == s)[0]
        counts = np.bincount(y[idx], minlength=3)
        print(f"{s:5s}: n={len(idx):3d}  Healthy={counts[0]:3d} Bleached={counts[1]:3d} Dead={counts[2]:3d}")

    train_idx = np.where(splits == 'train')[0]
    val_idx = np.where(splits == 'val')[0]
    test_idx = np.where(splits == 'test')[0]

    train_ds = SeqDataset(X[train_idx], y[train_idx], lengths[train_idx])
    val_ds = SeqDataset(X[val_idx], y[val_idx], lengths[val_idx])
    test_ds = SeqDataset(X[test_idx], y[test_idx], lengths[test_idx])
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    print(f"\nclass weights (train-derived): {class_weights.tolist()}")

    final_results = {}
    for name, ModelCls in [('BiLSTM+Attention', BiLSTMAttention), ('Plain LSTM', PlainLSTM)]:
        best = grid_search(ModelCls, name, train_ds, val_ds, class_weights)
        y_true, y_pred = evaluate(best['model'], test_loader)
        acc = report(y_true, y_pred, f"{name} -- TEST SET (best config: {best['cfg']})")
        rep = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=CLASSES,
                                     output_dict=True, zero_division=0)
        final_results[name] = {
            'cfg': best['cfg'], 'acc': acc, 'macro_f1': rep['macro avg']['f1-score'],
            'healthy_f1': rep['Healthy']['f1-score'], 'bleached_f1': rep['Bleached']['f1-score'],
            'dead_f1': rep['Dead']['f1-score']
        }

    print(f"\n{'='*70}\nFINAL COMPARISON (test set, evaluated once per model after val-based tuning)\n{'='*70}")
    for name, r in final_results.items():
        print(f"{name:20s} cfg={r['cfg']}  acc={r['acc']:.4f}  macroF1={r['macro_f1']:.4f}  "
              f"H={r['healthy_f1']:.4f} B={r['bleached_f1']:.4f} D={r['dead_f1']:.4f}")


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_expanded.json'
    main(path)
