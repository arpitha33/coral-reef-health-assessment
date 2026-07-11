import json, os
import numpy as np
import matplotlib.pyplot as plt

HISTORY_PATH = os.path.expanduser("~/coral_project/lstm_results/lstm_attention_results.json")
OUTPUT_PATH  = os.path.expanduser("~/coral_project/plots/convergence_paper.png")
WINDOW       = 10
BEST_EPOCH   = 3
BEST_VAL_ACC = 94.7

def moving_avg(arr, w):
    out = np.convolve(arr, np.ones(w)/w, mode='valid')
    pad = np.full(w - 1, np.nan)
    return np.concatenate([pad, out])

with open(HISTORY_PATH) as f:
    data = json.load(f)
history = data['history']

epochs = np.array([d['epoch']  for d in history])
tr_acc = np.array([d['tr_acc'] for d in history], float)
vl_acc = np.array([d['vl_acc'] for d in history], float)

if tr_acc.max() <= 1.0:
    tr_acc *= 100
    vl_acc *= 100

print(f"Epochs: {len(epochs)}  |  best val = {vl_acc.max():.1f}% @ epoch {epochs[vl_acc.argmax()]}")
print(f"Train range: {tr_acc.min():.1f}% – {tr_acc.max():.1f}%")
print(f"Val range:   {vl_acc.min():.1f}% – {vl_acc.max():.1f}%")

fig, ax = plt.subplots(figsize=(11, 6))

# raw (faint)
ax.plot(epochs, tr_acc, color='#93c5fd', lw=0.9, alpha=0.35, label='Train acc (raw)')
ax.plot(epochs, vl_acc, color='#fca5a5', lw=0.9, alpha=0.35, label='Val acc (raw)')

# smoothed
tr_sm = moving_avg(tr_acc, WINDOW)
vl_sm = moving_avg(vl_acc, WINDOW)
ax.plot(epochs, tr_sm, color='#2563eb', lw=2.2, label='Train acc (10-ep avg)')
ax.plot(epochs, vl_sm, color='#dc2626', lw=2.2, label='Val acc (10-ep avg)')

# best checkpoint vertical line
ax.axvline(BEST_EPOCH, color='#16a34a', lw=1.5, ls='--')
ax.annotate(f'Best checkpoint\nepoch {BEST_EPOCH} → {BEST_VAL_ACC}%',
            xy=(BEST_EPOCH, BEST_VAL_ACC),
            xytext=(18, 75),
            fontsize=9,
            arrowprops=dict(arrowstyle='->', color='#16a34a', lw=1.2),
            color='#16a34a')

# plateau annotation
plateau_start = 50
plateau_val = float(np.nanmean(vl_sm[plateau_start:]))
ax.annotate(f'Plateau ≈ {plateau_val:.1f}%\n(stable from ~ep 50)',
            xy=(100, plateau_val),
            xytext=(105, plateau_val - 12),
            fontsize=8.5,
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.0),
            color='gray')

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_ylim(0, 105)
ax.set_xlim(0, 155)
ax.set_xticks(range(0, 151, 10))
ax.set_yticks(range(0, 101, 10))
ax.legend(fontsize=9, loc='lower right')
ax.set_title('Bi-LSTM + Attention — Training Curves (150 Epochs)\n'
             'faint = raw per-epoch  ·  bold = 10-epoch moving average', fontsize=11)
ax.grid(axis='both', alpha=0.2)
ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches='tight')
print(f"Saved → {OUTPUT_PATH}")
plt.show()
