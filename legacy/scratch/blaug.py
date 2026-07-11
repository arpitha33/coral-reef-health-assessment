import cv2, os
import albumentations as A

ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")

SOURCES = [
    "coral.v1i.yolov8",
    "Classification of Corals.v3",
    "Kaggle/coral-health-detection.yolov8",
    "video_frames_split",
]

# Stronger augmentation focused on underwater bleaching appearance
aug = A.Compose([
    A.RandomBrightnessContrast(
        brightness_limit=0.4, contrast_limit=0.3, p=0.8),
    A.Blur(blur_limit=5, p=0.6),
    A.HueSaturationValue(
        hue_shift_limit=25, sat_shift_limit=30, val_shift_limit=20, p=0.8),
    A.CLAHE(p=0.5),
], bbox_params=A.BboxParams(
    format='yolo', label_fields=['class_labels'], min_visibility=0.3))

total = 0
for ds in SOURCES:
    idir = os.path.join(ANN, ds, "train", "images")
    ldir = os.path.join(ANN, ds, "train", "labels")
    if not os.path.isdir(idir): continue

    frames = [f for f in os.listdir(idir)
              if f.lower().endswith(('.jpg','.png'))
              and 'Zone' not in f
              and '_aug' not in f]  # skip already-augmented

    count = 0
    for fname in frames:
        lpath = os.path.join(ldir, os.path.splitext(fname)[0] + '.txt')
        if not os.path.exists(lpath): continue

        # Only process images that contain Bleached (class 1)
        bboxes, labels = [], []
        has_bleached = False
        with open(lpath) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls = int(parts[0])
                    coords = [min(max(float(v), 0.0), 1.0)
                              for v in parts[1:]]
                    if coords[2] > 0.01 and coords[3] > 0.01:
                        labels.append(cls)
                        bboxes.append(coords)
                        if cls == 1:
                            has_bleached = True

        if not has_bleached or not bboxes: continue

        img = cv2.imread(os.path.join(idir, fname))
        if img is None: continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Create 2 extra copies per Bleached image
        for i in range(2):
            try:
                result = aug(image=img_rgb, bboxes=bboxes,
                            class_labels=labels)
                if not result['bboxes']: continue
                aug_img = cv2.cvtColor(result['image'], cv2.COLOR_RGB2BGR)
                stem = os.path.splitext(fname)[0]
                cv2.imwrite(os.path.join(idir, f"{stem}_bleach{i}.jpg"),
                           aug_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                with open(os.path.join(ldir, f"{stem}_bleach{i}.txt"), 'w') as f:
                    for cls, box in zip(result['class_labels'],
                                       result['bboxes']):
                        f.write(f"{cls} "
                                f"{' '.join(f'{v:.6f}' for v in box)}\n")
                count += 1
            except: continue

    total += count
    print(f"  ✅ {ds}: +{count} Bleached-targeted copies")

print(f"\nTotal added: {total}")
print("Re-run step22.py after this to update final/ and check new class balance")

