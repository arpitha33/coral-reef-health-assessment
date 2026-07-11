"""
attention_viz.py
Visualizes soft attention weights from Bi-LSTM model.
Shows which frames in a sequence the model focused on to make its decision.
"""

import os, json, torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch.nn as nn
import torch.nn.functional as F

MODEL_PATH   = os.path.expanduser("~/coral_project/model/lstm_attention.pt")
DATASET_PATH = os.path.expanduser("~/coral_project/tracking/lstm_dataset.json")
OUTPUT_DIR   = os.path.expanduser("~/coral_project/attention_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES    = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CLASS_COLORS = {0: "#00C850", 1: "#FFB400", 2: "#DC3232"}
N_CLASSES  = 3
N_FEATURES = 4
SEQ_LEN    = 50
HIDDEN     = 128
N_LAYERS   = 2
DROPOUT    = 0.3
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ── Model (must match lstm_attention.py) ─────────────────────────────────────
class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out).squeeze(-1)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        context = (lstm_out * weights).sum(dim=1)
        return context, weights.squeeze(-1)

class BiLSTMAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.bilstm   = nn.LSTM(N_FEATURES, HIDDEN, N_LAYERS,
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

# ── Load model ────────────────────────────────────────────────────────────────
model = BiLSTMAttention().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("✓ Bi-LSTM+Attention model loaded")

# ── Load dataset ──────────────────────────────────────────────────────────────
with open(DATASET_PATH) as f:
    data = json.load(f)
X_all = data["X"]
y_all = data["y"]
print(f"✓ Dataset loaded: {len(X_all)} sequences")

# ── Pick one sample per class for visualization ───────────────────────────────
samples = {}
for i, label in enumerate(y_all):
    if label not in samples:
        samples[label] = i
    if len(samples) == N_CLASSES:
        break

print(f"\nVisualizing attention for {len(samples)} sequences...\n")

fig, axes = plt.subplots(len(samples), 1, figsize=(14, 4 * len(samples)))
if len(samples) == 1:
    axes = [axes]

for plot_idx, (label, seq_idx) in enumerate(sorted(samples.items())):
    seq = np.array(X_all[seq_idx], dtype=np.float32)

    # Pad or trim to SEQ_LEN
    if seq.shape[0] < SEQ_LEN:
        pad = np.zeros((SEQ_LEN - seq.shape[0], N_FEATURES), dtype=np.float32)
        seq = np.concatenate([seq, pad], axis=0)
    else:
        seq = seq[:SEQ_LEN]

    tensor = torch.tensor(seq).unsqueeze(0).to(DEVICE)  # [1, SEQ_LEN, N_FEATURES]

    with torch.no_grad():
        logits, attn_weights = model(tensor, return_attn=True)

    pred_cls   = int(logits.argmax(1).item())
    confidence = float(torch.softmax(logits, dim=1).max().item())
    attn       = attn_weights.squeeze().cpu().numpy()  # [SEQ_LEN]
    frames     = np.arange(1, SEQ_LEN + 1)

    ax = axes[plot_idx]
    color = CLASS_COLORS.get(pred_cls, "#888888")

    # Bar chart of attention weights
    bars = ax.bar(frames, attn, color=color, alpha=0.75, width=0.9)

    # Highlight top-5 most attended frames
    top5_idx = np.argsort(attn)[-5:]
    for i in top5_idx:
        bars[i].set_alpha(1.0)
        bars[i].set_edgecolor("black")
        bars[i].set_linewidth(1.2)
        ax.annotate(f"f{i+1}", xy=(i+1, attn[i]),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', fontsize=7, fontweight='bold')

    true_label = CLASSES.get(label, "Unknown")
    pred_label = CLASSES.get(pred_cls, "Unknown")
    match = "✓" if pred_cls == label else "✗"

    ax.set_title(
        f"Sequence {seq_idx} | True: {true_label} | "
        f"Predicted: {pred_label} ({confidence:.1%}) {match}",
        fontsize=11, fontweight='bold', color=color if pred_cls == label else "red")
    ax.set_xlabel("Frame index in sequence", fontsize=9)
    ax.set_ylabel("Attention weight", fontsize=9)
    ax.set_xlim(0, SEQ_LEN + 1)
    ax.set_ylim(0, attn.max() * 1.3)
    ax.grid(axis='y', alpha=0.3)

    # Legend
    patch = mpatches.Patch(color=color, alpha=0.75, label=f"Attention weight — {pred_label}")
    ax.legend(handles=[patch], fontsize=8, loc='upper right')

    print(f"  Seq {seq_idx} | True={true_label} | Pred={pred_label} | Conf={confidence:.1%} | {match}")
    print(f"  Top-5 attended frames: {sorted(top5_idx + 1)}")

plt.suptitle("Bi-LSTM Soft Attention — Temporal Explainability\n"
             "(darker bars = frames model focused on most)",
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()

out = os.path.join(OUTPUT_DIR, "attention_weights.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Attention visualization saved → {out}")
