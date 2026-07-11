import json, os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUTPUT = os.path.expanduser("~/coral_project/plots")
os.makedirs(OUTPUT, exist_ok=True)

# ── load history ──────────────────────────────────────────────────────────────
JSON = os.path.expanduser("~/coral_project/lstm_results/lstm_attention_results.json")
with open(JSON) as f:
    data = json.load(f)

history = data['history']
epochs  = [h['epoch']  for h in history]
tr_acc  = [h['tr_acc'] * 100 for h in history]
vl_acc  = [h['vl_acc'] * 100 for h in history]

# ── 1. ABLATION BAR CHART ─────────────────────────────────────────────────────
models = ["SVM", "Random\nForest", "Plain\nLSTM", "Bi-LSTM", "Bi-LSTM\n+Attention"]
acc    = [66.8, 62.7, 84.2, 91.5, 94.7]
colors = ["#B4B2A9","#B4B2A9","#85B7EB","#378ADD","#1D9E75"]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(models, acc, color=colors, width=0.55, edgecolor='white', linewidth=0.8)
for bar, v in zip(bars, acc):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{v}%", ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_ylim(55, 100)
ax.set_ylabel("Validation Accuracy (%)", fontsize=12)
ax.set_title("Ablation Study — Model Comparison", fontsize=13, fontweight='bold')
ax.axhline(y=94.7, color='#1D9E75', linestyle='--', linewidth=1, alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(handles=[
    mpatches.Patch(color='#B4B2A9', label='Baseline (non-temporal)'),
    mpatches.Patch(color='#378ADD', label='LSTM variants'),
    mpatches.Patch(color='#1D9E75', label='Proposed model'),
], fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "ablation_bar.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ ablation_bar.png")

# ── 2. CONVERGENCE PLOT ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(epochs, tr_acc, color='#378ADD', linewidth=1.5, label='Train accuracy')
ax.plot(epochs, vl_acc, color='#1D9E75', linewidth=2,   label='Val accuracy (Bi-LSTM+Attn)')
ax.axvline(x=3, color='#D85A30', linestyle='--', linewidth=1.2, alpha=0.7)
ax.text(4, min(vl_acc)+1, 'Converged\n(epoch 3)', color='#D85A30', fontsize=9)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_title("Bi-LSTM + Attention — Training Convergence", fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlim(1, max(epochs))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "convergence.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ convergence.png")

# ── 3. PER-CLASS F1 ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
classes = ["Healthy", "Bleached", "Dead"]
f1      = [0.96, 0.00, 0.91]
colors2 = ["#1D9E75", "#EF9F27", "#E24B4A"]
bars = ax.bar(classes, f1, color=colors2, width=0.45, edgecolor='white')
for bar, v in zip(bars, f1):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f"{v:.2f}", ha='center', va='bottom', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.1)
ax.set_ylabel("F1 Score", fontsize=12)
ax.set_title("Per-Class F1 Score — Bi-LSTM + Attention", fontsize=13, fontweight='bold')
ax.text(1, 0.05, "Only 1 val sample", ha='center', color='#993C1D', fontsize=9, style='italic')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "f1_per_class.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ f1_per_class.png")

print(f"\n✓ All 3 plots saved to {OUTPUT}")
