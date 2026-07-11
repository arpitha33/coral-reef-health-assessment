"""
groupkfold_eval.py
The PRIMARY reportable metric for the paper -- 5-fold cross-validation,
grouped by source video, so no video ever appears split across train/test
within a fold. This directly replaces the unverified "5-fold CV: 95.2%"
claim currently in the paper, which was NOT grouped by video.

Unlike lstm_attention_fixed.py's static 3-video test set, every one of
your 19 videos gets a turn being held out. This is what actually answers
"does this generalize across different reefs," which a single fixed test
split cannot -- your Dead class especially, since it currently leans on
one video (video88) for its entire test evaluation.
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

torch.manual_seed(42)
np.random.seed(42)

CLASSES = ['Healthy', 'Bleached', 'Dead']
DEVICE = torch.device('cpu')
N_SPLITS = 5

# Winning configs from lstm_final_demo.py's validation-based tuning --
# NOT re-tuned per fold (too slow on CPU for 5 folds x grid search).
# This checks stability of the configs already chosen, not new tuning.
MODEL_CONFIGS = {
    'BiLSTM+Attention': {'hidden_dim': 64, 'loss_type': 'weighted_ce'},
    'Plain LSTM': {'hidden_dim': 64, 'loss_type': 'focal'},
}

# same circularity flags as lstm_attention_fixed.py -- kept for reporting only
CIRCULAR_PARTIAL = {'coralvos_video75', 'coralvos_video79', 'coralvos_video8'}
CIRCULAR_FULL = {'coralvos_video26'}


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def is_circular(video, label):
    if video in CIRCULAR_FULL:
        return True
    if video in CIRCULAR_PARTIAL and label != 0:
        return True
    return False


def load_dataset(path):
    data = json.load(open(path))
    X = np.array(data['X'], dtype=np.float32)
    y_raw = data['y']
    y = np.array([np.argmax(v) if isinstance(v, (list, tuple)) else int(v)
                  for v in y_raw], dtype=np.int64)
    meta = data['meta']
    T = X.shape[1]
    lengths = np.array([min(m['n_frames'], T) for m in meta], dtype=np.int64)
    videos = np.array([m['video'] for m in meta])
    circular = np.array([is_circular(v, lbl) for v, lbl in zip(videos, y)])
    return X, y, lengths, videos, circular


class SeqDataset(Dataset):
    def __init__(self, X, y, lengths):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.lengths[idx]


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
        context = (out * weights).sum(dim=1)
        context = self.dropout(context)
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


def train_model(model, train_loader, val_loader, epochs=150, lr=5e-4, class_weights=None, loss_type='weighted_ce'):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=20, min_lr=1e-5)
    crit = FocalLoss(alpha=class_weights, gamma=2.0) if loss_type == 'focal' else nn.CrossEntropyLoss(weight=class_weights)
    best_val_acc = -1
    best_state = None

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
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                logits, _ = model(xb, lb)
                val_correct += (logits.argmax(1) == yb).sum().item()
                val_total += yb.size(0)
        val_acc = val_correct / val_total
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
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


def run_fold(fold_idx, X, y, lengths, videos, circular, class_weights_all,
             trainval_idx, test_idx):
    """One outer fold: carve val out of trainval (grouped, so no video split),
    train both models, evaluate on the held-out fold's test set exactly once."""
    trainval_groups = videos[trainval_idx]
    n_unique = len(set(trainval_groups))

    if n_unique >= 3:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        tr_rel, va_rel = next(gss.split(trainval_idx, groups=trainval_groups))
        train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[va_rel]
    else:
        # too few groups to carve a separate val -- reuse trainval for both
        # (checkpoint selection is weaker here, flagged in the output)
        train_idx, val_idx = trainval_idx, trainval_idx

    train_ds = SeqDataset(X[train_idx], y[train_idx], lengths[train_idx])
    val_ds = SeqDataset(X[val_idx], y[val_idx], lengths[val_idx])
    test_ds = SeqDataset(X[test_idx], y[test_idx], lengths[test_idx])
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    counts = np.bincount(y[train_idx], minlength=3).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32)

    test_counts = np.bincount(y[test_idx], minlength=3)
    fold_results = {'test_videos': sorted(set(videos[test_idx])), 'test_counts': test_counts.tolist()}

    for name, ModelCls in [('BiLSTM+Attention', BiLSTMAttention), ('Plain LSTM', PlainLSTM)]:
        cfg = MODEL_CONFIGS[name]
        torch.manual_seed(fold_idx)
        model = ModelCls(hidden_dim=cfg['hidden_dim']).to(DEVICE)
        crit_weights = class_weights if cfg['loss_type'] != 'focal' else class_weights
        model, _ = train_model(model, train_loader, val_loader, epochs=150,
                                class_weights=class_weights, loss_type=cfg['loss_type'])
        y_true, y_pred = evaluate(model, test_loader)
        acc = accuracy_score(y_true, y_pred)
        present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        rep = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=CLASSES,
                                     output_dict=True, zero_division=0)
        fold_results[name] = {
            'acc': acc, 'macro_f1': rep['macro avg']['f1-score'],
            'healthy_f1': rep['Healthy']['f1-score'],
            'bleached_f1': rep['Bleached']['f1-score'],
            'dead_f1': rep['Dead']['f1-score'],
        }
    return fold_results


def main(dataset_path):
    X, y, lengths, videos, circular = load_dataset(dataset_path)
    unique_videos = sorted(set(videos))
    print(f"Total sequences: {len(X)}  |  unique videos: {len(unique_videos)}")
    print(f"Videos: {unique_videos}\n")

    gkf = GroupKFold(n_splits=N_SPLITS)
    all_fold_results = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(gkf.split(X, y, groups=videos)):
        print(f"\n{'='*70}\nFOLD {fold_idx+1}/{N_SPLITS}\n{'='*70}")
        test_videos = sorted(set(videos[test_idx]))
        test_counts = np.bincount(y[test_idx], minlength=3)
        print(f"Held-out videos: {test_videos}")
        print(f"Held-out class counts: Healthy={test_counts[0]} Bleached={test_counts[1]} Dead={test_counts[2]}")
        for c in [0, 1, 2]:
            if test_counts[c] == 0:
                print(f"  !! WARNING: fold {fold_idx+1} has ZERO {CLASSES[c]} examples in test -- "
                      f"that class's F1 for this fold is not meaningful")

        fr = run_fold(fold_idx, X, y, lengths, videos, circular, None, trainval_idx, test_idx)
        all_fold_results.append(fr)
        for name in ['BiLSTM+Attention', 'Plain LSTM']:
            r = fr[name]
            print(f"  {name:20s} acc={r['acc']:.4f}  macroF1={r['macro_f1']:.4f}  "
                  f"H={r['healthy_f1']:.4f} B={r['bleached_f1']:.4f} D={r['dead_f1']:.4f}")

    print(f"\n{'='*70}\nFINAL -- {N_SPLITS}-fold grouped CV (report this as your primary metric)\n{'='*70}")
    for name in ['BiLSTM+Attention', 'Plain LSTM']:
        accs = np.array([fr[name]['acc'] for fr in all_fold_results])
        macros = np.array([fr[name]['macro_f1'] for fr in all_fold_results])
        healthy = np.array([fr[name]['healthy_f1'] for fr in all_fold_results])
        bleached = np.array([fr[name]['bleached_f1'] for fr in all_fold_results])
        dead = np.array([fr[name]['dead_f1'] for fr in all_fold_results])
        print(f"\n{name}:")
        print(f"  Accuracy   : {accs.mean():.4f} ± {accs.std():.4f}   per-fold: {np.round(accs,4).tolist()}")
        print(f"  Macro F1   : {macros.mean():.4f} ± {macros.std():.4f}")
        print(f"  Healthy F1 : {healthy.mean():.4f} ± {healthy.std():.4f}")
        print(f"  Bleached F1: {bleached.mean():.4f} ± {bleached.std():.4f}")
        print(f"  Dead F1    : {dead.mean():.4f} ± {dead.std():.4f}")

    print(f"\nNote: any fold-level warnings above about zero-count classes mean this many "
          f"independent videos still isn't quite enough to guarantee every class in every "
          f"fold -- worth naming directly in your limitations section rather than hiding it.")


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_expanded.json'
    main(path)
