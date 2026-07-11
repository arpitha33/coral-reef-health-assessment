"""
Replot Bi-LSTM training curves for paper submission.
Replaces the noisy "convergence at epoch 3" plot with:
  - Raw accuracy (faint, background)
  - 10-epoch moving average (bold, foreground)
  - Best checkpoint annotation
  - Loss subplot (if loss data available)

Usage:
  python replot_convergence.py --history ~/coral_project/bilstm_history.pkl
  OR edit HISTORY_PATH below to point at your .pkl / .json file.
"""

import pickle, json, os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────────
HISTORY_PATH = os.path.expanduser("~/coral_project/bilstm_history.pkl")
OUTPUT_PATH  = os.path.expanduser("~/coral_project/plots/convergence_paper.png")
WINDOW       = 10          # moving-average window (epochs)
BEST_EPOCH   = 3           # from your training log
BEST_VAL_ACC = 94.7
# ─────────────────────────────────────────────────────────────────────────────

def moving_avg(arr, w):
    out = np.convolve(arr, np.ones(w)/w, mode='valid')
    # pad front so length matches original
    pad = np.full(w - 1, np.nan)
    return np.concatenate([pad, out])

def load_history(path):
    """Handles .pkl (list-of-dicts) or .json."""
    p = Path(path)
    if not p.exists():
        print(f"[ERROR] File not found: {path}")
        sys.exit(1)
    if p.suffix == '.pkl':
        with open(p, 'rb') as f:
            data = pickle.load(f)
        # data may be the list directly, or wrapped in dict
        if isinstance(data, dict):
            history = data.get('history', data)
        else:
            history = data
    else:
        with open(p) as f:
            data = json.load(f)
        if isinstance(data, dict):
            history = data.get('history', data)
        else:
            history = data

    # normalise: list-of-dicts → arrays
    if isinstance(history, list) and isinstance(history[0], dict):
        epochs   = [d['epoch']   for d in history]
        tr_acc   = [d['tr_acc']  for d in history]
        vl_acc   = [d['vl_acc']  for d in history]
        tr_loss  = [d.get('tr_loss', None)  for d in history]
        vl_loss  = [d.get('vl_loss', None)  for d in history]
    else:
        raise ValueError("Unrecognised history format.")

    return (np.array(epochs), np.array(tr_acc, float),
            np.array(vl_acc, float), tr_loss, vl_loss)

def plot(epochs, tr_acc, vl_acc, tr_loss, vl_loss):
    has_loss = tr_loss[0] is not None

    fig, axes = plt.subplots(1 + int(has_loss), 1,
                             figsize=(9, 5 if not has_loss else 8),
                             sharex=True)
    if not has_loss:
        axes = [axes]

    ax = axes[0]

    # ── raw (faint) ──
    ax.plot(epochs, tr_acc, color='#93c5fd', lw=0.8, alpha=0.4, label='_nolegend_')
    ax.plot(epochs, vl_acc, color='#fca5a5', lw=0.8, alpha=0.4, label='_nolegend_')

    # ── smoothed ──
    tr_sm = moving_avg(tr_acc, WINDOW)
    vl_sm = moving_avg(vl_acc, WINDOW)
    ax.plot(epochs, tr_sm, color='#2563eb', lw=2.0, label='Train acc (smoothed)')
    ax.plot(epochs, vl_sm, color='#dc2626', lw=2.0, label='Val acc (smoothed)')

    # ── best checkpoint marker ──
    ax.axvline(BEST_EPOCH, color='#16a34a', lw=1.4, ls='--')
    ax.annotate(f'Best checkpoint\nepoch {BEST_EPOCH} → {BEST_VAL_ACC}%',
                xy=(BEST_EPOCH, BEST_VAL_ACC),
                xytext=(BEST_EPOCH + len(epochs)*0.06, BEST_VAL_ACC - 12),
                fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color='#16a34a', lw=1.2),
                color='#16a34a')

    # ── stable zone annotation ──
    stable_start = WINDOW  # after moving avg kicks in
    ax.axhspan(82, 97, alpha=0.04, color='#2563eb')
    ax.text(len(epochs)*0.55, 98.5,
            'Stable training zone  (85–95%)',
            fontsize=8, color='#2563eb', alpha=0.7)

    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(fontsize=9, loc='lower right')
    ax.set_title('Bi-LSTM + Attention — Training Convergence\n'
                 '(faint = raw per-epoch · bold = 10-epoch moving average)',
                 fontsize=11)
    ax.grid(axis='y', alpha=0.25)
    ax.spines[['top','right']].set_visible(False)

    # ── loss subplot ──
    if has_loss:
        ax2 = axes[1]
        tr_l = np.array(tr_loss, float)
        vl_l = np.array(vl_loss, float)
        ax2.plot(epochs, tr_l, color='#93c5fd', lw=0.8, alpha=0.4)
        ax2.plot(epochs, vl_l, color='#fca5a5', lw=0.8, alpha=0.4)
        ax2.plot(epochs, moving_avg(tr_l, WINDOW), color='#2563eb', lw=2.0, label='Train loss')
        ax2.plot(epochs, moving_avg(vl_l, WINDOW), color='#dc2626', lw=2.0, label='Val loss')
        ax2.axvline(BEST_EPOCH, color='#16a34a', lw=1.4, ls='--')
        ax2.set_ylabel('Loss', fontsize=11)
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.legend(fontsize=9, loc='upper right')
        ax2.grid(axis='y', alpha=0.25)
        ax2.spines[['top','right']].set_visible(False)
    else:
        axes[0].set_xlabel('Epoch', fontsize=11)

    plt.tight_layout()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches='tight')
    print(f"[OK] Saved → {OUTPUT_PATH}")
    plt.show()

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--history', default=HISTORY_PATH)
    ap.add_argument('--output',  default=OUTPUT_PATH)
    ap.add_argument('--window',  type=int, default=WINDOW)
    args = ap.parse_args()
    HISTORY_PATH = args.history
    OUTPUT_PATH  = args.output
    WINDOW       = args.window

    epochs, tr_acc, vl_acc, tr_loss, vl_loss = load_history(HISTORY_PATH)
    print(f"Loaded {len(epochs)} epochs  |  "
          f"best val = {vl_acc.max():.1f}% @ epoch {epochs[vl_acc.argmax()]}")
    plot(epochs, tr_acc, vl_acc, tr_loss, vl_loss)
