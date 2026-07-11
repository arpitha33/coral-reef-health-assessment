"""
plot_convergence.py — fixed for actual JSON keys (tr_acc, vl_acc)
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
    h        = data["history"]
    epochs   = [e["epoch"]  for e in h]
    tr_acc   = [e["tr_acc"] * 100 for e in h]
    val_acc  = [e["vl_acc"] * 100 for e in h]
    best_acc = data["best_val_acc"] * 100
    best_ep  = val_acc.index(max(val_acc)) + 1
    tr_loss  = [e["tr_loss"] for e in h] if "tr_loss" in h[0] else None
    val_loss = [e["vl_loss"] for e in h] if "vl_loss" in h[0] else None
    return epochs, tr_acc, val_acc, tr_loss, val_loss, best_acc, best_ep

# ── Plot 1: BiLSTM+Attention ──────────────────────────────────
print("Plotting BiLSTM+Attention...")
epochs, tr_acc, val_acc, tr_loss, val_loss, best_acc, best_ep = load_history(ATTN_JSON)

has_loss = tr_loss is not None
fig, axes = plt.subplots(1, 2 if has_loss else 1, figsize=(13 if has_loss else 7, 5))
ax1 = axes[0] if has_loss else axes
fig.suptitle("Bi-LSTM + Temporal Attention — Training Curves (150 Epochs)", fontsize=13, fontweight='bold')

ax1.plot(epochs, tr_acc,  label="Train Accuracy", color="#1F77B4", linewidth=1.5)
ax1.plot(epochs, val_acc, label="Val Accuracy",   color="#FF7F0E", linewidth=2)
ax1.axvline(x=best_ep, color='green', linestyle='--', alpha=0.8,
            label=f"Best epoch {best_ep} → {best_acc:.1f}%")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy over Epochs")
ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 105)

if has_loss:
    ax2 = axes[1]
    ax2.plot(epochs, tr_loss,  label="Train Loss", color="#1F77B4", linewidth=1.5)
    ax2.plot(epochs, val_loss, label="Val Loss",   color="#FF7F0E", linewidth=2)
    ax2.axvline(x=best_ep, color='green', linestyle='--', alpha=0.8, label=f"Best epoch {best_ep}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.set_title("Loss over Epochs")
    ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
out1 = os.path.join(PLOT_DIR, "bilstm_attention_curves.png")
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {out1}")

# ── Plot 2: Plain LSTM ────────────────────────────────────────
print("Plotting Plain LSTM...")
epochs2, tr_acc2, val_acc2, tr_loss2, val_loss2, best_acc2, best_ep2 = load_history(PLAIN_JSON)

has_loss2 = tr_loss2 is not None
fig, axes = plt.subplots(1, 2 if has_loss2 else 1, figsize=(13 if has_loss2 else 7, 5))
ax1 = axes[0] if has_loss2 else axes
fig.suptitle("Plain LSTM — Training Curves (150 Epochs)", fontsize=13, fontweight='bold')

ax1.plot(epochs2, tr_acc2,  label="Train Accuracy", color="#1F77B4", linewidth=1.5)
ax1.plot(epochs2, val_acc2, label="Val Accuracy",   color="#FF7F0E", linewidth=2)
ax1.axvline(x=best_ep2, color='green', linestyle='--', alpha=0.8,
            label=f"Best epoch {best_ep2} → {best_acc2:.1f}%")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy over Epochs")
ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 105)

if has_loss2:
    ax2 = axes[1]
    ax2.plot(epochs2, tr_loss2,  label="Train Loss", color="#1F77B4", linewidth=1.5)
    ax2.plot(epochs2, val_loss2, label="Val Loss",   color="#FF7F0E", linewidth=2)
    ax2.axvline(x=best_ep2, color='green', linestyle='--', alpha=0.8)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.set_title("Loss over Epochs")
    ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
out2 = os.path.join(PLOT_DIR, "plain_lstm_curves.png")
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {out2}")

# ── Plot 3: Comparison ────────────────────────────────────────
print("Plotting comparison...")
fig, ax = plt.subplots(figsize=(9, 5))
fig.suptitle("Plain LSTM vs Bi-LSTM + Attention — Val Accuracy", fontsize=13, fontweight='bold')

ax.plot(epochs2, val_acc2, label=f"Plain LSTM       (best: {best_acc2:.1f}%)",
        color="#1F77B4", linewidth=2, linestyle='--')
ax.plot(epochs,  val_acc,  label=f"BiLSTM+Attention (best: {best_acc:.1f}%)",
        color="#FF7F0E", linewidth=2)
ax.set_xlabel("Epoch"); ax.set_ylabel("Val Accuracy (%)")
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 105)

plt.tight_layout()
out3 = os.path.join(PLOT_DIR, "lstm_comparison.png")
plt.savefig(out3, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {out3}")

print(f"\nDone! 3 plots saved to: {PLOT_DIR}")
print(f"BiLSTM best: epoch {best_ep} @ {best_acc:.1f}%")
print(f"Plain  best: epoch {best_ep2} @ {best_acc2:.1f}%")
if best_ep < (epochs[-1] * 0.8):
    print(f"  Model converged at epoch {best_ep} — 150 epochs was enough.")
else:
    print(f"  Model still improving near epoch {best_ep} — consider 200 epochs.")
