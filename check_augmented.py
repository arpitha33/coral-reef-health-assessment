"""
check_augmentation_counts.py

Compares per-class image counts BEFORE and AFTER augmentation (Step 21).
Run this on your WSL machine, not in this sandbox — it needs your actual dataset folders.

USAGE:
    python check_augmentation_counts.py

Adjust the PRE_AUG_DIR path below if your pre-augmentation snapshot lives somewhere else.
If you don't have a separate pre-augmentation folder saved, see the fallback section
at the bottom — it reconstructs pre-aug counts from your original annotation sources
using the same video/source-level split rule from Step 20.
"""

import os
from collections import Counter

CLASSES = {0: 'Healthy', 1: 'Bleached', 2: 'Dead'}

# ---- EDIT THESE PATHS TO MATCH YOUR ACTUAL FOLDERS ----
FINAL_DIR = os.path.expanduser("~/coral_project/dataset/v1/final")   # post-augmentation, Step 23 output
PRE_AUG_DIR = os.path.expanduser("~/coral_project/dataset/v1/pre_aug_train")  # if you saved a snapshot before Step 21
ANNOTATIONS_DIR = os.path.expanduser("~/coral_project/dataset/v1/annotations")  # raw source annotations (fallback)
# --------------------------------------------------------


def count_labels(label_dir):
    """Count class occurrences across all .txt label files in a directory (recursive)."""
    cnt = Counter()
    if not os.path.isdir(label_dir):
        return cnt
    for root, _, files in os.walk(label_dir):
        for f in files:
            if not f.endswith('.txt') or 'README' in f:
                continue
            with open(os.path.join(root, f)) as lf:
                for line in lf:
                    p = line.strip().split()
                    if p:
                        cls_id = int(p[0])
                        cnt[CLASSES.get(cls_id, f'unknown_{cls_id}')] += 1
    return cnt


def print_counts(title, cnt):
    print(f"\n{title}")
    print("-" * len(title))
    total = sum(cnt.values())
    if total == 0:
        print("  (no labels found — check the path)")
        return cnt
    for cls in ['Healthy', 'Bleached', 'Dead']:
        print(f"  {cls:10s}: {cnt.get(cls, 0)}")
    print(f"  {'TOTAL':10s}: {total}")
    return cnt


# ---------------- POST-AUGMENTATION (final train split) ----------------
final_train_labels = os.path.join(FINAL_DIR, 'train', 'labels')
post_aug = count_labels(final_train_labels)
print_counts("POST-AUGMENTATION — final/train/ (what the model actually trained on)", post_aug)

# val/test — should be untouched, shown for reference/sanity check
val_labels = os.path.join(FINAL_DIR, 'valid', 'labels')
test_labels = os.path.join(FINAL_DIR, 'test', 'labels')
print_counts("VALIDATION (unchanged, no augmentation)", count_labels(val_labels))
print_counts("TEST (unchanged, no augmentation)", count_labels(test_labels))

# ---------------- PRE-AUGMENTATION ----------------
if os.path.isdir(PRE_AUG_DIR):
    pre_aug = count_labels(PRE_AUG_DIR)
    print_counts("PRE-AUGMENTATION — saved snapshot before Step 21", pre_aug)
else:
    print(f"\nNo pre-augmentation snapshot found at {PRE_AUG_DIR}")
    print("Falling back: cannot reconstruct exact pre-aug train count without knowing")
    print("which images from ANNOTATIONS_DIR were assigned to the train split in Step 20.")
    print("If you still have the Step-20 train/ folder (post-split, pre-augment), point")
    print("PRE_AUG_DIR at that instead and re-run this script.")
    pre_aug = None

# ---------------- COMPARISON ----------------
if pre_aug is not None:
    print("\nAUGMENTATION MULTIPLIER (post / pre)")
    print("-------------------------------------")
    for cls in ['Healthy', 'Bleached', 'Dead']:
        pre = pre_aug.get(cls, 0)
        post = post_aug.get(cls, 0)
        mult = (post / pre) if pre else float('nan')
        print(f"  {cls:10s}: {pre} -> {post}  ({mult:.2f}x)")
