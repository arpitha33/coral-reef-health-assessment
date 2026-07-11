"""
STEP 21 — Local Augmentation
Handles all 4 sources at once. Coral-pathology automatically skipped.
Augments training set only. Val and test untouched.
Run from anywhere: python3 step21_augment.py
"""

import cv2, os, random
import albumentations as A
import numpy as np

ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")

# Coral-pathology skipped — pre-augmented 11.1x
# class.v1i.folder skipped — excluded
SOURCES = [
    "coral.v1i.yolov8",
    "Classification of Corals.v3",
    "Kaggle/coral-health-detection.yolov8",
    "video_frames_split",
]

aug = A.Compose([
    A.Blur(blur_limit=3, p=0.5),
    A.GaussNoise(var_limit=(5.0, 25.0), p=0.4),
    A.RandomBrightnessContrast(
        brightness_limit=0.3, contrast_limit=0.2, p=0.6),
    A.Rotate(limit=15, border_mode=cv2.BORDER_REPLICATE, p=0.5),
    A.HueSaturationValue(
        hue_shift_limit=20, sat_shift_limit=20, val_shift_limit=10, p=0.4),
], bbox_params=A.BboxParams(
    format='yolo',
    label_fields=['class_labels'],
    min_visibility=0.3))

def augment_source(ds_name):
    idir = os.path.join(ANN, ds_name, "train", "images")
    ldir = os.path.join(ANN, ds_name, "train", "labels")

    if not os.path.isdir(idir):
        print(f"  ❌ Not found: {idir}")
        return 0

    frames = [f for f in os.listdir(idir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))
              and 'Zone' not in f]

    count = 0
    skipped = 0

    for fname in frames:
        img_path = os.path.join(idir, fname)
        lbl_path = os.path.join(ldir, os.path.splitext(fname)[0] + '.txt')

        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Read labels
        bboxes, class_labels = [], []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            cls = int(parts[0])
                            coords = list(map(float, parts[1:]))
                            # Clamp to [0,1] to avoid albumentations errors
                            coords = [min(max(v, 0.0), 1.0) for v in coords]
                            if coords[2] > 0.01 and coords[3] > 0.01:
                                class_labels.append(cls)
                                bboxes.append(coords)
                        except ValueError:
                            pass

        if not bboxes:
            skipped += 1
            continue

        try:
            result = aug(image=img_rgb, bboxes=bboxes,
                        class_labels=class_labels)
        except Exception as e:
            skipped += 1
            continue

        if not result['bboxes']:
            skipped += 1
            continue

        aug_img = cv2.cvtColor(result['image'], cv2.COLOR_RGB2BGR)
        stem = os.path.splitext(fname)[0]
        aug_iname = f"{stem}_aug.jpg"
        aug_lname = f"{stem}_aug.txt"

        cv2.imwrite(os.path.join(idir, aug_iname), aug_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(ldir, aug_lname), 'w') as f:
            for cls, box in zip(result['class_labels'], result['bboxes']):
                f.write(f"{cls} {' '.join(f'{v:.6f}' for v in box)}\n")
        count += 1

    return count, skipped

print("=" * 55)
print("  STEP 21 — LOCAL AUGMENTATION")
print("  Training set only | Coral-pathology skipped")
print("=" * 55)

total_aug = 0
for ds in SOURCES:
    print(f"\n{ds}")
    result = augment_source(ds)
    if isinstance(result, tuple):
        aug_count, skip_count = result
        total_aug += aug_count
        print(f"  ✅ {aug_count} augmented copies created")
        if skip_count:
            print(f"  ⚠️  {skip_count} images skipped (no labels / unreadable)")
    
print(f"\n{'=' * 55}")
print(f"  Total augmented images created: {total_aug}")
print(f"  Coral-pathology: skipped (pre-augmented)")
print(f"  Val / test sets: untouched")
print(f"\n  Ready for Step 22 merge.")
print(f"{'=' * 55}")
