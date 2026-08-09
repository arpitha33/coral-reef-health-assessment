"""
check_augmentation_counts.py — v2, correct paths
Run from ~/coral_project
"""

import os
from collections import Counter

CLASSES = {0: 'Healthy', 1: 'Bleached', 2: 'Dead'}

FINAL_DIR = os.path.expanduser("~/coral_project/data/raw/dataset/v1")
ANNOTATIONS_DIR = os.path.expanduser("~/coral_project/data/raw/dataset/v1/ANNOTATIONS/annotations")


def count_labels(label_dir):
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


def find_split_dir(base, split_names, sub='labels'):
    """Try common split folder name variants (train/valid/val, etc)."""
    for name in split_names:
        p = os.path.join(base, name, sub)
        if os.path.isdir(p):
            return p
    return None


def print_counts(title, cnt):
    print(f"\n{title}")
    print("-" * len(title))
    total = sum(cnt.values())
    if total == 0:
        print("  (no labels found)")
        return
    for cls in ['Healthy', 'Bleached', 'Dead']:
        print(f"  {cls:10s}: {cnt.get(cls, 0)}")
    print(f"  {'TOTAL':10s}: {total}")


# find train/valid/test regardless of exact naming
train_dir = find_split_dir(FINAL_DIR, ['train'])
val_dir = find_split_dir(FINAL_DIR, ['valid', 'val'])
test_dir = find_split_dir(FINAL_DIR, ['test'])

print(f"Using FINAL_DIR = {FINAL_DIR}")
print(f"  train labels dir found: {train_dir}")
print(f"  valid labels dir found: {val_dir}")
print(f"  test  labels dir found: {test_dir}")

post_aug = count_labels(train_dir) if train_dir else Counter()
print_counts("POST-AUGMENTATION — train/ (what the model actually trained on)", post_aug)
print_counts("VALIDATION (unchanged)", count_labels(val_dir) if val_dir else Counter())
print_counts("TEST (unchanged)", count_labels(test_dir) if test_dir else Counter())

# raw source annotations (pre-split, pre-augment) — best available "before" reference
print_counts("RAW SOURCE ANNOTATIONS — all datasets combined, pre-split/pre-augment (ANNOTATIONS_DIR)",
             count_labels(ANNOTATIONS_DIR))

print("\nNOTE: RAW SOURCE ANNOTATIONS above is everything before the train/val/test split")
print("(not the exact pre-augmentation train-only count). If you want the precise")
print("pre-aug train number, it's whatever the train split contained right after Step 20")
print("and before Step 21 — if that intermediate folder isn't saved, this combined raw")
print("count is the closest honest reference to report.")
