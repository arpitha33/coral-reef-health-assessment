"""
attention_viz.py
Visualizes the Bi-LSTM+Attention model's per-timestep attention weights
for one representative test-set sequence per class (Healthy/Bleached/Dead).

Picks sequences specifically from your held-out TEST videos (video8,
video107, video88) so this is showing genuine held-out behavior, not a
training example the model has already seen.

Run: python attention_viz.py lstm_dataset_expanded.json lstm_attention_final.pt
"""

import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

CLASSES = ['Healthy', 'Bleached', 'Dead']
CLASS_COLORS = {0: '#22c55e', 1: '#f59e0b', 2: '#ef4444'}

# same 3 videos used as the held-out test set throughout this project
PREFERRED_TEST_VIDEO = {0: 'coralvos_video8', 1: 'coralvos_video107', 2: 'coralvos_video88'}

OUTPUT_DIR = os.path.expanduser("~/coral_project/attention_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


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


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    model = BiLSTMAttention(hidden_dim=ckpt['config']['hidden_dim'],
                             attn_dim=ckpt['config']['attn_dim'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def pick_example_sequences(dataset_path):
    """One sequence per class, preferring the model's actual held-out test video."""
    data = json.load(open(dataset_path))
    X = np.array(data['X'], dtype=np.float32)
    y = np.array([np.argmax(v) if isinstance(v, (list, tuple)) else int(v) for v in data['y']],
                 dtype=np.int64)
    meta = data['meta']
    T = X.shape[1]

    picks = {}
    # first pass: prefer the designated test video for that class
    for i, m in enumerate(meta):
        cls = int(y[i])
        if cls in picks:
            continue
        if m['video'] == PREFERRED_TEST_VIDEO.get(cls):
            length = min(m['n_frames'], T)
            if length >= 8:  # want a reasonably long sequence to visualize
                picks[cls] = (i, length, m['video'], m['coral'])

    # fallback: any sequence of that class, if the preferred video didn't have one
    for i, m in enumerate(meta):
        cls = int(y[i])
        if cls in picks:
            continue
        length = min(m['n_frames'], T)
        if length >= 8:
            picks[cls] = (i, length, m['video'], m['coral'])

    return X, y, picks, T


def main(dataset_path, checkpoint_path):
    model = load_model(checkpoint_path)
    X, y, picks, T = pick_example_sequences(dataset_path)

    missing = [CLASSES[c] for c in [0, 1, 2] if c not in picks]
    if missing:
        print(f"WARNING: could not find a usable sequence for: {missing}")

    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 3.2 * len(picks)))
    if len(picks) == 1:
        axes = [axes]
    fig.patch.set_facecolor('#0a1628')

    for ax, cls in zip(axes, sorted(picks.keys())):
        idx, length, video, coral = picks[cls]
        x_sample = torch.tensor(X[idx:idx+1], dtype=torch.float32)
        len_tensor = torch.tensor([length], dtype=torch.long)

        with torch.no_grad():
            logits, weights = model(x_sample, len_tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_cls = int(probs.argmax())
            pred_conf = float(probs[pred_cls])

        w = weights[0, :length].numpy()
        correct = "✓" if pred_cls == cls else "✗"
        col = CLASS_COLORS[cls]
        bar_colors = ['#4FD1C5' if wi == w.max() else col for wi in w]

        ax.bar(range(length), w, color=bar_colors, width=0.85)
        ax.set_title(
            f"True: {CLASSES[cls]}  (video: {video})  |  "
            f"Predicted: {CLASSES[pred_cls]} ({pred_conf:.2f}) {correct}",
            color='white', fontsize=11, fontweight='bold', loc='left')
        ax.set_xlabel("timestep (frame index within tracked sequence)", color='#94a3b8', fontsize=9)
        ax.set_ylabel("attention weight", color='#94a3b8', fontsize=9)
        ax.set_facecolor('#112240')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values():
            spine.set_color('#334155')

        peak_t = int(np.argmax(w))
        ax.annotate(f"peak: t={peak_t}", xy=(peak_t, w[peak_t]),
                    xytext=(peak_t, w[peak_t] + 0.02 * max(w)),
                    color='#4FD1C5', fontsize=8, ha='center')

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "attention_weights_all_classes.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#0a1628')
    plt.close()
    print(f"\n✓ Saved -> {out_path}")

    for cls in sorted(picks.keys()):
        idx, length, video, coral = picks[cls]
        print(f"  {CLASSES[cls]}: sequence '{coral}' from '{video}' (length {length})")


if __name__ == '__main__':
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else 'lstm_dataset_expanded.json'
    checkpoint_path = sys.argv[2] if len(sys.argv) > 2 else 'lstm_attention_final.pt'
    main(dataset_path, checkpoint_path)
