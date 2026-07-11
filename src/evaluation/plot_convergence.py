"""
plot_convergence.py
Run: python plot_convergence.py
Saves plots to ~/coral_project/plots/
"""

import json, os
import matplotlib.pyplot as plt

BASE     = os.path.expanduser("~/coral_project")
PLOT_DIR = os.path.join(BASE, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

ATTN_JSON  = os.path.join(BASE, "lstm_results/lstm_attention_results.json")
PLAIN_JSON = os.path.join(BASE, "lstm_results/lstm_plain_results.json")

def load_history(path):
    with open(path) as f:
        data = json.load(f)
    h = data["history"]
    epochs    = [e["epoch"]   for e in h]
    tr_acc    = [e["tr_acc"]  * 100 for e in h]
    val_acc   = [e["val_acc"] * 100 for e in h]
    tr_loss   = [e["tr_loss"]  for e in h]
    val_loss  = [e["val_loss"] for e in h]
    best_acc  = data["best_val_acc"] * 100
    best_ep   = val_acc.index(max(val_acc)) + 1
    return epochs, tr_acc, val_acc, tr_loss, val_loss, best_acc, best_ep

# ── Plot 1: BiLSTM+Attention accuracy + loss ──────────────────
print("Plotting BiLSTM+Attention...")
epochs, tr_acc, val_acc, tr_loss, val_loss, best_acc, best_ep = load_history(ATTN_JSON)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Bi-LSTM + Temporal Attention — Training Curves (150 Epochs)", fontsize=13, fontweight='bold')

ax1.plot(epochs, tr_acc,  label="Train Accuracy", color="#1F77B4", linewidth=1.5)
ax1.plot(epochs, val_acc, label="Val Accuracy",   color="#FF7F0E", linewidth=2)
ax1.axvline(x=best_ep, color='green', linestyle='--', alpha=0.7, label=f"Best epoch {best_ep} ({best_acc:.1f}%)")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 105)

ax2.plot(epochs, tr_loss,  label="Train Loss", color="#1F77B4", linewidth=1.5)
ax2.plot(epochs, val_loss, label="Val Loss",   color="#FF7F0E", linewidth=2)
ax2.axvline(x=best_ep, color='green', linestyle='--', alpha=0.7, label=f"Best epoch {best_ep}")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.set_title("Loss"); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
out1 = os.path.join(PLOT_DIR, "bilstm_attention_curves.png")
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {out1}")

# ── Plot 2: Plain LSTM accuracy + loss ────────────────────────
print("Plotting Plain LSTM...")
epochs, tr_acc, val_acc, tr_loss, val_loss, best_acc, best_ep = load_history(PLAIN_JSON)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Plain LSTM — Training Curves (150 Epochs)", fontsize=13, fontweight='bold')

ax1.plot(epochs, tr_acc,  label="Train Accuracy", color="#1F77B4", linewidth=1.5)
ax1.plot(epochs, val_acc, label="Val Accuracy",   color="#FF7F0E", linewidth=2)
ax1.axvline(x=best_ep, color='green', linestyle='--', alpha=0.7, label=f"Best epoch {best_ep} ({best_acc:.1f}%)")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 105)

ax2.plot(epochs, tr_loss,  label="Train Loss", color="#1F77B4", linewidth=1.5)
ax2.plot(epochs, val_loss, label="Val Loss",   color="#FF7F0E", linewidth=2)
ax2.axvline(x=best_ep, color='green', linestyle='--', alpha=0.7, label=f"Best epoch {best_ep}")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.set_title("Loss"); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
out2 = os.path.join(PLOT_DIR, "plain_lstm_curves.png")
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {out2}")

# ── Plot 3: Side-by-side comparison ───────────────────────────
print("Plotting comparison...")
e1, ta1, va1, tl1, vl1, ba1, be1 = load_history(ATTN_JSON)
e2, ta2, va2, tl2, vl2, ba2, be2 = load_history(PLAIN_JSON)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Plain LSTM vs Bi-LSTM + Attention — Comparison", fontsize=13, fontweight='bold')

ax1.plot(e2, va2, label=f"Plain LSTM (best: {ba2:.1f}%)",      color="#1F77B4", linewidth=2, linestyle='--')
ax1.plot(e1, va1, label=f"BiLSTM+Attention (best: {ba1:.1f}%)", color="#FF7F0E", linewidth=2)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Val Accuracy (%)")
ax1.set_title("Validation Accuracy"); ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 105)

ax2.plot(e2, vl2, label="Plain LSTM",         color="#1F77B4", linewidth=2, linestyle='--')
ax2.plot(e1, vl1, label="BiLSTM+Attention",   color="#FF7F0E", linewidth=2)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val Loss")
ax2.set_title("Validation Loss"); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
out3 = os.path.join(PLOT_DIR, "lstm_comparison.png")
plt.savefig(out3, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {out3}")

print(f"\nDone. All 3 plots saved to {PLOT_DIR}")
print("Check bilstm_attention_curves.png — if val accuracy flatlines before epoch 150, model converged early.")
