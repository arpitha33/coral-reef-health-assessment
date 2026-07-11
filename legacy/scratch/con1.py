import json, os, sys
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

# load
with open(HISTORY_PATH) as f:
    data = json.load(f)
history = data['history']

epochs  = np.array([d['epoch']  for d in history])
tr_acc  = np.array([d['tr_acc'] for d in history], float)
vl_acc  = np.array([d['vl_acc'] for d in history], float)

# convert 0-1 → 0-100 if needed
if tr_acc.max() <= 1.0:
    tr_acc *= 100
    vl_acc *= 100

print(f"Epochs: {len(epochs)}  |  best val = {vl_acc.max():.1f}% @ epoch {epochs[vl_acc.argmax()]}")

fig, ax = plt.subplots(figsize=(10, 5))

# raw (faint)
ax.plot(epochs, tr_acc, color='#93c5fd', lw=0.8, alpha=0.4)
ax.plot(epochs, vl_acc, color='#fca5a5', lw=0.8, alpha=0.4)

# smoothed
tr_sm = moving_avg(tr_acc, WINDOW)
vl_sm = moving_avg(vl_acc, WINDOW)
ax.plot(epochs, tr_sm, color='#2563eb', lw=2.2, label='Train acc (smoothed)')
ax.plot(epochs, vl_sm, color='#dc2626', lw=2.2, label='Val acc (smoothed)')

# best checkpoint
ax.axvline(BEST_EPOCH, color='#16a34a', lw=1.5, ls='--')
ax.annotate(f'Best checkpoint\nepoch {BEST_EPOCH} → {BEST_VAL_ACC}%',
            xy=(BEST_EPOCH, BEST_VAL_ACC),
            xytext=(BEST_EPOCH + len(epochs)*0.07, BEST_VAL_ACC - 15),
            fontsize=9,
            arrowprops=dict(arrowstyle='->', color='#16a34a', lw=1.2),
            color='#16a34a')

# stable zone
ax.axhspan(80, 100, alpha=0.04, color='#2563eb')
ax.text(len(epochs)*0.5, 101.5, 'Stable training zone (80–100%)',
        fontsize=8.5, color='#2563eb', alpha=0.7)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_ylim(0, 107)
ax.set_xlim(0, epochs.max() + 2)
ax.set_yticks(range(0, 101, 20))
ax.legend(fontsize=10, loc='lower right')
ax.set_title('Bi-LSTM + Attention — Training Convergence\n'
             '(faint = raw per-epoch  ·  bold = 10-epoch moving average)', fontsize=11)
ax.grid(axis='y', alpha=0.25)
ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches='tight')
print(f"Saved → {OUTPUT_PATH}")
plt.show()
