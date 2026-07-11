"""
STEP 22 — Merge All Sources + Write data.yaml + Validate
All paths locked to Arpitha's exact folder structure.
Run: python3 step22.py
"""

import os, shutil, json, yaml
from collections import Counter

BASE  = os.path.expanduser("~/coral_project/dataset/v1")
ANN   = os.path.join(BASE, "ANNOTATIONS", "annotations")
FINAL = os.path.join(BASE, "final")
CLS   = ['Healthy', 'Bleached', 'Dead']
IMG_EXTS = {'.jpg', '.jpeg', '.png'}

# Sources to merge — False = skip
SOURCES = {
    "coral.v1i.yolov8":                          True,
    "Classification of Corals.v3":               True,
    "Coral-pathology.v2i.yolov8":                True,
    "Kaggle/coral-health-detection.yolov8":      True,
    "video_frames_split":                         True,
    "class.v1i.folder":                          False,  # excluded
    "video_frames":                              False,  # raw, replaced by video_frames_split
}

# Create final directory structure
for sp in ['train', 'val', 'test']:
    os.makedirs(os.path.join(FINAL, sp, 'images'), exist_ok=True)
    os.makedirs(os.path.join(FINAL, sp, 'labels'), exist_ok=True)

def copy_split(src_i, src_l, split):
    if not os.path.isdir(src_i):
        return 0
    n = 0
    for f in os.listdir(src_i):
        if os.path.splitext(f)[1].lower() not in IMG_EXTS:
            continue
        if 'Zone' in f:
            continue
        shutil.copy2(os.path.join(src_i, f),
                     os.path.join(FINAL, split, 'images', f))
        lf = os.path.splitext(f)[0] + '.txt'
        lsrc = os.path.join(src_l, lf)
        if os.path.exists(lsrc):
            shutil.copy2(lsrc,
                         os.path.join(FINAL, split, 'labels', lf))
        n += 1
    return n

print("=" * 60)
print("  STEP 22 — MERGING ALL SOURCES")
print("=" * 60)

merged_sources = []
for ds, include in SOURCES.items():
    dp = os.path.join(ANN, ds)
    if not include:
        print(f"\n  ✋ SKIP  {ds}")
        continue
    if not os.path.isdir(dp):
        print(f"\n  ❌ NOT FOUND: {dp}")
        print(f"     Check folder name inside ANNOTATIONS/annotations/")
        continue

    ds_total = 0
    split_counts = {}
    # Roboflow uses 'valid', we use 'val' — handle both
    for src_sp, dst_sp in [('train', 'train'), ('valid', 'val'),
                            ('val',   'val'),   ('test',  'test')]:
        n = copy_split(
            os.path.join(dp, src_sp, 'images'),
            os.path.join(dp, src_sp, 'labels'),
            dst_sp)
        if n:
            split_counts[dst_sp] = split_counts.get(dst_sp, 0) + n
            ds_total += n

    if ds_total:
        merged_sources.append(ds)
        counts_str = "  ".join(f"{k}:{v}" for k, v in split_counts.items())
        print(f"\n  ✅ {ds}")
        print(f"     {counts_str}  →  total: {ds_total}")
    else:
        print(f"\n  ⚠️  {ds} — 0 images copied (check folder structure)")

# Count class distribution across all labels
print(f"\n{'=' * 60}")
print("  Counting class distribution...")
cnt = Counter()
for sp in ['train', 'val', 'test']:
    ld = os.path.join(FINAL, sp, 'labels')
    for lf in os.listdir(ld):
        if not lf.endswith('.txt'):
            continue
        with open(os.path.join(ld, lf)) as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts) == 5:
                    try:
                        cnt[CLS[int(parts[0])]] += 1
                    except (IndexError, ValueError):
                        pass

# Write metadata.json
splits_count = {s: len(os.listdir(os.path.join(FINAL, s, 'images')))
                for s in ['train', 'val', 'test']}
total_images = sum(splits_count.values())

meta = {
    "version":            "v1",
    "classes":            CLS,
    "class_distribution": dict(cnt),
    "sources":            sorted(set(merged_sources)),
    "splits":             splits_count,
    "total_images":       total_images
}
meta_path = os.path.join(BASE, 'metadata.json')
with open(meta_path, 'w') as jf:
    json.dump(meta, jf, indent=2)

# Write data.yaml
yaml_path = os.path.join(BASE, 'data.yaml')
with open(yaml_path, 'w') as f:
    yaml.dump({
        'path':  BASE,
        'train': 'final/train/images',
        'val':   'final/val/images',
        'test':  'final/test/images',
        'nc':    3,
        'names': CLS
    }, f, default_flow_style=False)

# Validate data.yaml
with open(yaml_path) as f:
    d = yaml.safe_load(f)

print(f"\n{'=' * 60}")
print("  RESULTS")
print(f"{'=' * 60}")
print(f"  train: {splits_count['train']}")
print(f"  val:   {splits_count['val']}")
print(f"  test:  {splits_count['test']}")
print(f"  TOTAL: {total_images}")
print(f"\n  Class distribution (bounding boxes):")
for cls, n in cnt.items():
    pct = n / max(sum(cnt.values()), 1) * 100
    print(f"    {cls:10s}  {n:6d}  ({pct:.1f}%)")

print(f"\n  data.yaml checks:")
checks = [
    ('nc == 3',         d.get('nc') == 3),
    ('3 class names',   len(d.get('names', [])) == 3),
    ('train path ✅',   os.path.isdir(os.path.join(BASE, d.get('train', '')))),
    ('val path ✅',     os.path.isdir(os.path.join(BASE, d.get('val', '')))),
    ('test path ✅',    os.path.isdir(os.path.join(BASE, d.get('test', '')))),
]
all_ok = True
for name, ok in checks:
    print(f"    {'✅' if ok else '❌'} {name}")
    if not ok:
        all_ok = False

print(f"\n{'=' * 60}")
if all_ok:
    print("  ✅ Step 22 complete. Run Step 23 next.")
else:
    print("  ❌ Fix issues above before Step 23.")
print(f"{'=' * 60}")
