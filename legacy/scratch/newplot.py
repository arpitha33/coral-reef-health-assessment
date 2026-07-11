"""
Run this on your WSL machine:
    python3 generate_all_plots.py

Generates 4 publication-ready plots:
    1. ablation_bar.png
    2. bilstm_training_curves.png
    3. convergence_plot.png
    4. lstm_comparison.png

All saved to ~/coral_project/plots/
"""

import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ATTN_PATH  = os.path.expanduser("~/coral_project/lstm_results/lstm_attention_results.json")
PLAIN_PATH = os.path.expanduser("~/coral_project/lstm_results/lstm_plain_results.json")
OUT_DIR    = os.path.expanduser("~/coral_project/plots")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'axes.linewidth': 0.8,
})

def load_history(path):
    with open(path) as f:
        d = json.load(f)
    h = d['history']
    epochs = np.array([x['epoch'] for x in h])
    tr = np.array([x['tr_acc'] for x in h], float)
    vl = np.array([x['vl_acc'] for x in h], float)
    if tr.max() <= 1.0:
        tr *= 100; vl *= 100
    return epochs, tr, vl

def moving_avg(arr, w=10):
    out = np.convolve(arr, np.ones(w)/w, mode='valid')
    pad = np.full(w - 1, np.nan)
    return np.concatenate([pad, out])

epochs_a, tr_a, vl_a = load_history(ATTN_PATH)
epochs_p, tr_p, vl_p = load_history(PLAIN_PATH)

best_ep   = int(epochs_a[vl_a.argmax()])
best_val  = round(vl_a.max(), 1)
plateau   = round(float(np.nanmean(vl_a[49:])), 1) if len(vl_a) > 50 else round(vl_a.mean(), 1)
plain_best = round(vl_p.max(), 1)

print(f"Attn  — peak {best_val}% @ epoch {best_ep} | plateau {plateau}%")
print(f"Plain — peak {plain_best}%")


# ── PLOT 1: Ablation bar chart ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

models  = ['SVM', 'Random\nForest', 'Plain\nLSTM', 'Bi-LSTM', 'Bi-LSTM +\nAttention']
accs    = [66.8, 62.7, 84.2, 91.5, plateau]
colors  = ['#B4B2A9','#B4B2A9','#85B7EB','#85B7EB','#1D9E75']
labels  = ['Baseline (non-temporal)', 'Baseline (non-temporal)',
           'LSTM variants', 'LSTM variants', 'Proposed model']

bars = ax.bar(models, accs, color=colors, width=0.55, edgecolor='white', linewidth=0.5)

for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6,
            f'{acc}%', ha='center', va='bottom', fontsize=10.5, fontweight='bold')

ax.set_ylim(55, 102)
ax.set_ylabel('Validation accuracy (%)', fontsize=11)
ax.set_title('Ablation study — model comparison', fontsize=12, fontweight='bold', pad=12)
ax.axhline(plateau, color='#1D9E75', lw=1.2, ls='--', alpha=0.5)

legend_patches = [
    mpatches.Patch(color='#B4B2A9', label='Baseline (non-temporal)'),
    mpatches.Patch(color='#85B7EB', label='LSTM variants'),
    mpatches.Patch(color='#1D9E75', label='Proposed model'),
]
ax.legend(handles=legend_patches, fontsize=9, loc='lower right')
plt.tight_layout()
p1 = os.path.join(OUT_DIR, 'ablation_bar.png')
plt.savefig(p1, dpi=180, bbox_inches='tight')
plt.close()
print(f"Saved {p1}")


# ── PLOT 2: Bi-LSTM + Attention training curves ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(epochs_a, tr_a, color='#B5D4F4', lw=0.9, alpha=0.4)
ax.plot(epochs_a, vl_a, color='#F5C4B3', lw=0.9, alpha=0.4)
ax.plot(epochs_a, moving_avg(tr_a), color='#185FA5', lw=2.2, label='Train accuracy')
ax.plot(epochs_a, moving_avg(vl_a), color='#993C1D', lw=2.2, label='Val accuracy')

ax.axvline(best_ep, color='#1D9E75', lw=1.4, ls='--')
ax.annotate(f'Best checkpoint\nepoch {best_ep} → {best_val}%',
            xy=(best_ep, best_val),
            xytext=(best_ep + len(epochs_a)*0.08, best_val - 14),
            fontsize=9,
            arrowprops=dict(arrowstyle='->', color='#1D9E75', lw=1.2),
            color='#1D9E75')

ax.axhline(plateau, color='#888780', lw=1, ls=':', alpha=0.7)
ax.text(len(epochs_a)*0.55, plateau + 1.2,
        f'Stable plateau ≈ {plateau}%', fontsize=8.5, color='#5F5E5A')

ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_ylim(0, 105)
ax.set_xlim(0, epochs_a.max() + 2)
ax.set_title('Bi-LSTM + Attention — training curves (150 epochs)\n'
             'faint = raw per-epoch  ·  bold = 10-epoch moving average',
             fontsize=11, fontweight='bold', pad=10)
ax.legend(fontsize=10, loc='lower right')
plt.tight_layout()
p2 = os.path.join(OUT_DIR, 'bilstm_attention_curves.png')
plt.savefig(p2, dpi=180, bbox_inches='tight')
plt.close()
print(f"Saved {p2}")


# ── PLOT 3: Convergence plot ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

sm_tr = moving_avg(tr_a)
sm_vl = moving_avg(vl_a)

ax.plot(epochs_a, tr_a, color='#B5D4F4', lw=0.8, alpha=0.3)
ax.plot(epochs_a, vl_a, color='#F5C4B3', lw=0.8, alpha=0.3)
ax.plot(epochs_a, sm_tr, color='#185FA5', lw=2.2, label='Train accuracy (smoothed)')
ax.plot(epochs_a, sm_vl, color='#993C1D', lw=2.2, label='Val accuracy (smoothed)')

ax.axvline(best_ep, color='#1D9E75', lw=1.4, ls='--')
ax.text(best_ep + 1, 30, f'Best checkpoint\n(epoch {best_ep})',
        fontsize=8.5, color='#1D9E75')

if len(epochs_a) > 50:
    ax.axvspan(50, epochs_a.max(), alpha=0.04, color='#185FA5')
    ax.text(epochs_a.max()*0.6, plateau + 2,
            f'Converged — plateau ≈ {plateau}%', fontsize=8.5, color='#185FA5', alpha=0.8)

ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_ylim(0, 105)
ax.set_xlim(0, epochs_a.max() + 2)
ax.set_title('Bi-LSTM + Attention — training convergence',
             fontsize=12, fontweight='bold', pad=10)
ax.legend(fontsize=10, loc='lower right')
plt.tight_layout()
p3 = os.path.join(OUT_DIR, 'convergence.png')
plt.savefig(p3, dpi=180, bbox_inches='tight')
plt.close()
print(f"Saved {p3}")


# ── PLOT 4: LSTM comparison ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(epochs_p, vl_p, color='#F5C4B3', lw=0.8, alpha=0.35)
ax.plot(epochs_a, vl_a, color='#B5D4F4', lw=0.8, alpha=0.35)
ax.plot(epochs_p, moving_avg(vl_p), color='#993C1D', lw=2.2,
        ls='--', label=f'Plain LSTM (best: {plain_best}%)')
ax.plot(epochs_a, moving_avg(vl_a), color='#185FA5', lw=2.2,
        label=f'Bi-LSTM + Attention (best: {best_val}%, plateau: {plateau}%)')

ax.axhline(plateau,    color='#185FA5', lw=1, ls=':', alpha=0.5)
ax.axhline(plain_best, color='#993C1D', lw=1, ls=':', alpha=0.5)

ax.annotate('Plain LSTM memorizes\nsmall val set',
            xy=(epochs_p[vl_p.argmax()], plain_best),
            xytext=(epochs_p[vl_p.argmax()] + 5, plain_best - 12),
            fontsize=8.5, color='#993C1D',
            arrowprops=dict(arrowstyle='->', color='#993C1D', lw=1.0))

ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Val accuracy (%)', fontsize=11)
ax.set_ylim(0, 105)
max_ep = max(epochs_a.max(), epochs_p.max())
ax.set_xlim(0, max_ep + 2)
ax.set_title('Plain LSTM vs Bi-LSTM + Attention — val accuracy',
             fontsize=12, fontweight='bold', pad=10)
ax.legend(fontsize=9, loc='lower right')
plt.tight_layout()
p4 = os.path.join(OUT_DIR, 'lstm_comparison.png')
plt.savefig(p4, dpi=180, bbox_inches='tight')
plt.close()
print(f"Saved {p4}")

print("\nAll 4 plots saved to ~/coral_project/plots/")
print(f"  ablation_bar.png         — Bi-LSTM bar shows {plateau}% (plateau)")
print(f"  bilstm_attention_curves.png")
print(f"  convergence.png")
print(f"  lstm_comparison.png")
