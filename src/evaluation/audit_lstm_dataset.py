"""
audit_lstm_dataset.py
Audits lstm_dataset.json to check:
1. Total sequences and class distribution
2. Whether video IDs are tracked (leakage check)
3. What train/val split looks like with random_state=42
4. Whether same-video sequences appear in both train and val

Run: python3 audit_lstm_dataset.py
"""

import os, json
import numpy as np
from collections import Counter
from pathlib import Path
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPO_ROOT / "legacy" / "datasets" / "lstm_dataset.json"
CLASSES       = {0: "Healthy", 1: "Bleached", 2: "Dead"}

print("=" * 60)
print("LSTM DATASET AUDIT")
print("=" * 60)

# ── Load dataset ──────────────────────────────────────────────
with open(DATASET_PATH) as f:
    data = json.load(f)

X       = data["X"]
y       = data["y"]
# Check if track_ids or video_ids are stored
track_ids  = data.get("track_ids", None)
video_ids  = data.get("video_ids", None)
seq_ids    = data.get("sequence_ids", None)

print(f"\n1. BASIC STATS")
print(f"   Total sequences : {len(X)}")
print(f"   Features/step   : {len(X[0][0]) if X else 'N/A'}")
print(f"   Sequence length : {len(X[0]) if X else 'N/A'}")

# Class distribution
dist = Counter(y)
print(f"\n2. CLASS DISTRIBUTION")
for cls_id, count in sorted(dist.items()):
    pct = count / len(y) * 100
    print(f"   {CLASSES.get(cls_id, cls_id):10s} : {count:4d} sequences ({pct:.1f}%)")

# Check for metadata
print(f"\n3. METADATA CHECK")
print(f"   track_ids stored  : {'Yes' if track_ids else 'No ← cannot check video-level leakage'}")
print(f"   video_ids stored  : {'Yes' if video_ids else 'No ← cannot check video-level leakage'}")
print(f"   sequence_ids stored: {'Yes' if seq_ids else 'No'}")
print(f"   All keys in JSON  : {list(data.keys())}")

# ── Simulate the exact train/val split used in training ───────
print(f"\n4. SIMULATED TRAIN/VAL SPLIT (random_state=42, test_size=0.2)")
indices = list(range(len(X)))
tr_idx, val_idx = train_test_split(
    indices, test_size=0.2, random_state=42)

y_tr  = [y[i] for i in tr_idx]
y_val = [y[i] for i in val_idx]

print(f"   Train sequences : {len(tr_idx)}")
print(f"   Val sequences   : {len(val_idx)}")

dist_tr  = Counter(y_tr)
dist_val = Counter(y_val)

print(f"\n   Train class distribution:")
for cls_id in sorted(dist_tr):
    print(f"     {CLASSES.get(cls_id, cls_id):10s}: {dist_tr[cls_id]}")

print(f"\n   Val class distribution:")
for cls_id in sorted(dist_val):
    print(f"     {CLASSES.get(cls_id, cls_id):10s}: {dist_val[cls_id]}")

# ── Check for duplicate sequences (same features in train and val)
print(f"\n5. DUPLICATE SEQUENCE CHECK")
# Convert sequences to hashable form to check overlap
def seq_hash(seq):
    return hash(str(np.array(seq).round(4).tolist()))

tr_hashes  = set(seq_hash(X[i]) for i in tr_idx)
val_hashes = set(seq_hash(X[i]) for i in val_idx)
overlap    = tr_hashes & val_hashes

print(f"   Duplicate sequences in train & val: {len(overlap)}")
if len(overlap) > 0:
    print(f"   ⚠ WARNING: {len(overlap)} identical sequences appear in both splits!")
else:
    print(f"   ✓ No exact duplicate sequences found")

# ── Sequence similarity check (near-duplicates from sliding window)
print(f"\n6. SLIDING WINDOW OVERLAP CHECK")
print(f"   Stride used during tracking: 10 frames")
print(f"   Sequence length: 50 frames")
print(f"   Overlap per adjacent sequence: 40 frames (80%)")
print(f"   ⚠ Adjacent sequences share 80% of frames — random split")
print(f"     does NOT separate these. Video-level split needed.")

# ── Summary ───────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"SUMMARY")
print(f"{'=' * 60}")
print(f"  ✗ No separate test set — only train/val split")
print(f"  ✗ Sliding window creates ~80% frame overlap between")
print(f"    adjacent sequences — random split causes leakage")
if not video_ids:
    print(f"  ✗ No video IDs stored — cannot verify video-level separation")
print(f"  → Reported 86.8% is val accuracy, not test accuracy")
print(f"  → For publication: acknowledge as limitation or re-run")
print(f"    ByteTrack with video-level splits")
print(f"{'=' * 60}")
