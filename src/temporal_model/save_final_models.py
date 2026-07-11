"""
save_final_models.py

Retrains the two winning configs found by lstm_final_demo.py's validation-based
tuning, ONE more time each, and saves the actual weights to disk. Nothing
downstream (EigenCAM, the Flask backend, attention_viz.py) can work without
this -- lstm_final_demo.py trained and evaluated these models but never
called torch.save(), so the weights vanished when that process ended.

Also re-evaluates on the test set as a sanity check -- the printed accuracy
here should closely match what lstm_final_demo.py reported (82.5% / 0.793
macro F1 for BiLSTM+Attention). Small differences are expected since training
is stochastic even with a fixed seed across PyTorch versions/hardware, but it
should NOT be wildly different -- if it is, something's wrong and stop before
using this checkpoint anywhere.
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

# The winning configs from lstm_final_demo.py's val-based hyperparameter search
WINNING_CONFIGS = {
    'BiLSTM+Attention': {'hidden_dim': 64, 'loss_type': 'weighted_ce'},
    'Plain LSTM':        {'hidden_dim': 64, 'loss_type': 'focal'},
}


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
    return X, y, lengths, np.array(videos), splits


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
        self.hidden_dim = hidden_dim
        self.attn_dim = attn_dim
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
        self.hidden_dim = hidden_dim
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

    best_val_macro_f1 = -1
    best_val_acc = -1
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
    return model


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for xb, yb, lb in loader:
        logits, _ = model(xb, lb)
        y_pred.extend(logits.argmax(1).tolist())
        y_true.extend(yb.tolist())
    return np.array(y_true), np.array(y_pred)


def main(dataset_path):
    X, y, lengths, videos, splits = load_dataset(dataset_path)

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

    model_classes = {'BiLSTM+Attention': BiLSTMAttention, 'Plain LSTM': PlainLSTM}
    save_names = {'BiLSTM+Attention': 'lstm_attention_final.pt', 'Plain LSTM': 'lstm_plain_final.pt'}

    for name, ModelCls in model_classes.items():
        cfg = WINNING_CONFIGS[name]
        print(f"\n{'='*60}\nTraining + saving: {name}  (config: {cfg})\n{'='*60}")
        torch.manual_seed(42)
        model = ModelCls(hidden_dim=cfg['hidden_dim']).to(DEVICE)
        model = train_model(model, train_loader, val_loader, class_weights,
                             loss_type=cfg['loss_type'], epochs=150, patience=30)

        y_true, y_pred = evaluate(model, test_loader)
        acc = accuracy_score(y_true, y_pred)
        rep = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=CLASSES,
                                     output_dict=True, zero_division=0)
        print(f"Sanity-check test accuracy: {acc:.4f}  (compare to lstm_final_demo.py's reported "
              f"number for this model -- should be close, not identical, since training is stochastic)")
        print(f"Macro F1: {rep['macro avg']['f1-score']:.4f}")

        save_path = save_names[name]
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_type': name,
            'config': {
                'n_features': 4,
                'hidden_dim': cfg['hidden_dim'],
                'attn_dim': 32 if name == 'BiLSTM+Attention' else None,
                'n_classes': 3,
                'dropout': 0.3,
            },
            'classes': CLASSES,
            'loss_type': cfg['loss_type'],
            'sanity_check_test_acc': acc,
            'sanity_check_macro_f1': rep['macro avg']['f1-score'],
            'video_split': VIDEO_SPLIT,
        }, save_path)
        print(f"✓ Saved -> {save_path}")

    print(f"\n{'='*60}\nDone. To load the model later (e.g. in EigenCAM or the Flask backend):\n{'='*60}")
    print("""
checkpoint = torch.load('lstm_attention_final.pt', map_location='cpu')
model = BiLSTMAttention(hidden_dim=checkpoint['config']['hidden_dim'],
                         attn_dim=checkpoint['config']['attn_dim'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
""")


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_expanded.json'
    main(path)
