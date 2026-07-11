"""
STEP 19 — Visual Sanity Check
Run BEFORE any merge or split.
Displays 12 random annotated images from each dataset with coloured bounding boxes.
Green=Healthy(0)  Yellow=Bleached(1)  Red=Dead(2)

HOW TO USE:
  python step19_visual_check.py
Output: sanity_<dataset>.png saved next to this script.
Run once per dataset — change DATASET_NAME below each time.
"""

import cv2, os, random
import matplotlib.pyplot as plt

ANN   = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")

CLS    = {0: "Healthy", 1: "Bleached", 2: "Dead"}
COLORS = {0: (0, 200, 80), 1: (255, 180, 0), 2: (220, 50, 50)}

# ── Change this for each dataset ──────────────────────────────────────────────
DATASET_NAME = "Kaggle"   # one of the 5 included sources
SPLIT        = "train"               # train / valid / test
# ──────────────────────────────────────────────────────────────────────────────

def check_dataset(ds_name, split="train"):
    idir = os.path.join(ANN, ds_name, split, "images")
    ldir = os.path.join(ANN, ds_name, split, "labels")

    if not os.path.isdir(idir):
        print(f"❌ Not found: {idir}")
        return

    imgs = [f for f in os.listdir(idir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not imgs:
        print(f"❌ No images found in {idir}")
        return

    sample = random.sample(imgs, min(12, len(imgs)))
    fig, axes = plt.subplots(3, 4, figsize=(18, 10))
    axes = axes.flatten()
    cls_counts = {0: 0, 1: 0, 2: 0}

    for ax, fname in zip(axes, sample):
        raw = cv2.imread(os.path.join(idir, fname))
        if raw is None:
            ax.axis('off')
            ax.set_title(f"UNREADABLE\n{fname[:18]}", fontsize=6, color='red')
            continue
        img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        lp = os.path.join(ldir, os.path.splitext(fname)[0] + '.txt')
        if os.path.exists(lp):
            with open(lp) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                    x1 = int((cx - bw / 2) * W)
                    y1 = int((cy - bh / 2) * H)
                    x2 = int((cx + bw / 2) * W)
                    y2 = int((cy + bh / 2) * H)
                    col = COLORS.get(cls_id, (200, 200, 200))
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(img, CLS.get(cls_id, str(cls_id)),
                                (x1, max(y1 - 5, 0)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
                    cls_counts[cls_id] = cls_counts.get(cls_id, 0) + 1
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(fname[:22], fontsize=6)

    fig.suptitle(
        f"{ds_name} / {split}  |  "
        f"Green=Healthy({cls_counts[0]})  "
        f"Yellow=Bleached({cls_counts[1]})  "
        f"Red=Dead({cls_counts[2]})",
        fontsize=11, fontweight='bold'
    )
    plt.tight_layout()
    out = f"sanity_{ds_name.replace('/', '_')}_{split}.png"
    plt.savefig(out, dpi=120)
    print(f"✅ Saved: {out}  |  Total images: {len(imgs)}")
    print(f"   Classes in sample → Healthy:{cls_counts[0]}  "
          f"Bleached:{cls_counts[1]}  Dead:{cls_counts[2]}")
    plt.show()

check_dataset("Kaggle", SPLIT)
