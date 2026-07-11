# ~/coral_project/augment_bleached.py
import os, cv2, random
import albumentations as A

TRAIN_IMG = os.path.expanduser("~/coral_project/dataset/v1/final/train/images")
TRAIN_LBL = os.path.expanduser("~/coral_project/dataset/v1/final/train/labels")

random.seed(42)

aug = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, p=0.4),
    A.GaussianBlur(blur_limit=3, p=0.3),
    A.Rotate(limit=15, p=0.4),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'],
                             min_visibility=0.3))

def has_bleached(lpath):
    with open(lpath) as f:
        return any(line.startswith('1 ') for line in f)

def is_original(fname):
    return "_aug" not in fname and "_bleach" not in fname

label_files = [
    f for f in os.listdir(TRAIN_LBL)
    if f.endswith('.txt')
    and is_original(f)
    and has_bleached(os.path.join(TRAIN_LBL, f))
]

random.shuffle(label_files)
print(f"Original Bleached source images: {len(label_files)}")

TARGET_NEW_BOXES = 2400  # 1592 + 2400 = ~4000
generated = 0
i = 0

while generated < TARGET_NEW_BOXES:
    lf = label_files[i % len(label_files)]
    i += 1

    img_name = lf.replace('.txt', '.jpg')
    img_path = os.path.join(TRAIN_IMG, img_name)
    lbl_path = os.path.join(TRAIN_LBL, lf)

    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    bboxes, class_labels = [], []
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                class_labels.append(int(float(parts[0])))
                bboxes.append([float(x) for x in parts[1:]])

    if not bboxes:
        continue

    try:
        result = aug(image=img, bboxes=bboxes, class_labels=class_labels)
    except Exception:
        continue

    if not result['bboxes']:
        continue

    suffix = f"_aug{i}"
    aug_img_name = img_name.replace('.jpg', f'{suffix}.jpg')
    aug_lbl_name = lf.replace('.txt', f'{suffix}.txt')

    out_img = cv2.cvtColor(result['image'], cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(TRAIN_IMG, aug_img_name), out_img)

    with open(os.path.join(TRAIN_LBL, aug_lbl_name), 'w') as f:
        for cls, bbox in zip(result['class_labels'], result['bboxes']):
            f.write(f"{cls} {' '.join(f'{x:.6f}' for x in bbox)}\n")

    new_bleached = sum(1 for c in result['class_labels'] if c == 1)
    generated += new_bleached

    if i % 200 == 0:
        print(f"Progress: {generated}/{TARGET_NEW_BOXES} new Bleached boxes")

print(f"\nDone. Generated {generated} new Bleached boxes")
