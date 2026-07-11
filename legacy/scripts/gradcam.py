import os, json, torch, cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch import nn

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.expanduser("~/coral_project/model/lstm_attention.pt")
SEQ_JSON     = os.path.expanduser("~/coral_project/lstm_results/lstm_attention_results.json")
FRAMES_DIR   = os.path.expanduser("~/coral_project/dataset/v1/final/val/images")
OUTPUT_DIR   = os.path.expanduser("~/coral_project/gradcam_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES    = {0: "Healthy", 1: "Bleached", 2: "Dead"}
COLORS     = {0: (0, 200, 80), 1: (255, 180, 0), 2: (220, 50, 50)}
INPUT_SIZE = 4      # [x_center, y_center, w, h] normalised features per timestep
HIDDEN     = 128
N_LAYERS   = 2
SEQ_LEN    = 10

# ── MODEL ────────────────────────────────────────────────────────────────────
class AttentionLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.attn = nn.Linear(hidden * 2, 1)

    def forward(self, lstm_out):
        # lstm_out: (batch, seq, hidden*2)
        weights = torch.softmax(self.attn(lstm_out).squeeze(-1), dim=1)  # (batch, seq)
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)           # (batch, hidden*2)
        return context, weights

class BiLSTMAttention(nn.Module):
    def __init__(self, input_size=4, hidden=128, n_layers=2, n_classes=3):
        super().__init__()
        self.bilstm = nn.LSTM(input_size, hidden, n_layers,
                            batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = AttentionLayer(hidden)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        out, _ = self.bilstm(x)          # (batch, seq, hidden*2)
        context, attn_w = self.attention(out)
        logits = self.fc(context)
        return logits, attn_w

# ── LOAD MODEL ───────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = BiLSTMAttention(INPUT_SIZE, HIDDEN, N_LAYERS, 3).to(device)

ckpt = torch.load(MODEL_PATH, map_location=device)
# handle both raw state_dict and wrapped checkpoint
state = ckpt.get("model_state_dict", ckpt)
model.load_state_dict(state)
model.eval()
print(f"✓ Model loaded from {MODEL_PATH}")

# ── HELPER: build a dummy sequence from bbox detections ──────────────────────
def make_sequence(bboxes, seq_len=SEQ_LEN):
    """bboxes: list of [x,y,w,h] normalised. Pads or truncates to seq_len."""
    arr = np.array(bboxes, dtype=np.float32)
    if len(arr) < seq_len:
        pad = np.zeros((seq_len - len(arr), 4), dtype=np.float32)
        arr = np.vstack([arr, pad])
    else:
        arr = arr[:seq_len]
    return torch.tensor(arr).unsqueeze(0).to(device)   # (1, seq_len, 4)

# ── GRAD-CAM on attention weights (attention map visualisation) ───────────────
def run_gradcam(seq_tensor, label=None):
    """Returns (predicted_class, confidence, attention_weights_np)"""
    seq_tensor.requires_grad_(True)
    logits, attn_w = model(seq_tensor)
    probs   = torch.softmax(logits, dim=1)
    pred    = probs.argmax(dim=1).item()
    conf    = probs[0, pred].item()

    target  = pred if label is None else label
    model.zero_grad()
    logits[0, target].backward()

    # attention weights as saliency over timesteps
    attn_np = attn_w.detach().cpu().numpy()[0]   # (seq_len,)
    return pred, conf, attn_np

# ── VISUALISE ─────────────────────────────────────────────────────────────────
def visualise(frame_path, bboxes, seq_idx=0):
    img = cv2.imread(frame_path)
    if img is None:
        print(f"  ✗ Cannot read {frame_path}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W    = img.shape[:2]

    seq_tensor     = make_sequence(bboxes)
    pred, conf, attn = run_gradcam(seq_tensor)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- left: frame with predicted label ---
    ax = axes[0]
    ax.imshow(img_rgb)
    col = [c/255 for c in COLORS[pred]]
    for i, (x, y, w, h) in enumerate(bboxes[:1]):   # draw first bbox
        x1, y1 = int((x - w/2)*W), int((y - h/2)*H)
        x2, y2 = int((x + w/2)*W), int((y + h/2)*H)
        rect = mpatches.Rectangle((x1, y1), x2-x1, y2-y1,
                                   linewidth=2, edgecolor=col, facecolor='none')
        ax.add_patch(rect)
    ax.set_title(f"Prediction: {CLASSES[pred]}  ({conf*100:.1f}%)", fontsize=13)
    ax.axis('off')

    # --- right: attention bar chart over timesteps ---
    ax2 = axes[1]
    ts  = np.arange(len(attn))
    bars = ax2.bar(ts, attn, color=[plt.cm.YlOrRd(v) for v in attn/attn.max()])
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Attention weight")
    ax2.set_title("Temporal attention (Grad-CAM proxy)")
    ax2.set_xticks(ts)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"gradcam_seq{seq_idx:03d}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved → {out_path}   [{CLASSES[pred]} {conf*100:.1f}%]")

# ── MAIN: grab sample frames + dummy bboxes from val set ─────────────────────
def main():
    frame_files = sorted([
        f for f in os.listdir(FRAMES_DIR)
        if f.lower().endswith(('.jpg', '.png'))
    ])[:6]   # process first 6 frames for report

    if not frame_files:
        print(f"✗ No frames found in {FRAMES_DIR}")
        return

    print(f"\nProcessing {len(frame_files)} frames...\n")
    for i, fname in enumerate(frame_files):
        fpath = os.path.join(FRAMES_DIR, fname)
        # Dummy bbox sequence — replace with real detections if available
        # Format: [x_center, y_center, width, height] normalised 0-1
        dummy_bboxes = [
            [0.50, 0.50, 0.30, 0.25],
            [0.52, 0.48, 0.31, 0.26],
            [0.51, 0.49, 0.29, 0.24],
            [0.50, 0.51, 0.30, 0.25],
            [0.53, 0.47, 0.28, 0.23],
            [0.50, 0.50, 0.30, 0.25],
            [0.49, 0.51, 0.31, 0.26],
            [0.52, 0.49, 0.30, 0.25],
            [0.51, 0.50, 0.29, 0.24],
            [0.50, 0.50, 0.30, 0.25],
        ]
        visualise(fpath, dummy_bboxes, seq_idx=i)

    print(f"\n✓ All outputs saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
