python3 - << 'EOF'
import os, yaml
from collections import Counter

ann = os.path.expanduser("~/coral_project/dataset/v1/annotations")

datasets = [
    "coral.v1i.yolov8",
    "Classification of Corals.v3",
    "Coral-pathology.v2i.yolov8",
    "class.v1i.folder"
]

for ds in datasets:
    dp = os.path.join(ann, ds)
    print(f"\n{'='*55}")
    print(f"📁 {ds}")
    
    if not os.path.isdir(dp):
        print(f"  ❌ Folder not found at: {dp}")
        continue

    yaml_path = os.path.join(dp, "data.yaml")
    if os.path.exists(yaml_path):
        with open(yaml_path) as f:
            try:
                d = yaml.safe_load(f)
                print(f"  ✅ data.yaml — nc={d.get('nc')} names={d.get('names')}")
            except:
                print(f"  ⚠️  data.yaml unreadable")
    else:
        print(f"  ❌ No data.yaml")

    total_labels = 0
    bad_format = []
    seg_format = []
    class_counts = Counter()
    splits_found = []

    for split in ["train", "valid", "test"]:
        sp = os.path.join(dp, split)
        if not os.path.isdir(sp):
            continue
        splits_found.append(split)
        ldir = os.path.join(sp, "labels")
        idir = os.path.join(sp, "images")
        imgs = len([f for f in os.listdir(idir) if f.lower().endswith(('.jpg','.png'))]) if os.path.isdir(idir) else 0
        lbls = 0
        if os.path.isdir(ldir):
            for f in os.listdir(ldir):
                if not f.endswith('.txt') or 'README' in f: continue
                lbls += 1
                with open(os.path.join(ldir, f)) as lf:
                    for line in lf:
                        p = line.strip().split()
                        if not p: continue
                        if len(p) == 5:
                            class_counts[int(p[0])] += 1
                        elif len(p) > 5:
                            seg_format.append(f)
                            break
                        else:
                            bad_format.append(f)
                            break
        total_labels += lbls
        print(f"  [{split}] {imgs} images · {lbls} labels")

    print(f"  Total labels: {total_labels}")
    if class_counts:
        print(f"  Class dist: { {k: v for k,v in sorted(class_counts.items())} }")
    if seg_format:
        print(f"  ⚠️  SEGMENTATION FORMAT ({len(seg_format)} files) — convert or skip")
    if bad_format:
        print(f"  ❌ Bad label format in {len(bad_format)} files")
    if total_labels == 0:
        print(f"  ❌ NO LABELS — needs annotation")
    elif not seg_format and not bad_format:
        print(f"  ✅ Valid YOLO detection format")
EOF
