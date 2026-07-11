import os, cv2

CLASS_MAP = {'Healthy': 0, 'Bleached': 1, 'Dead': 2}
BASE = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/class.v1i.folder")

for split in ['train', 'valid', 'test']:
    for cls_name, cls_id in CLASS_MAP.items():
        img_dir = os.path.join(BASE, split, cls_name)
        if not os.path.isdir(img_dir):
            continue
        for fname in os.listdir(img_dir):
            if not fname.lower().endswith(('.jpg', '.png')):
                continue
            # Write a full-image bounding box label
            lbl = f"{cls_id} 0.5 0.5 1.0 1.0\n"
            lbl_path = os.path.join(img_dir,
                                    fname.replace('.jpg','.txt').replace('.png','.txt'))
            with open(lbl_path, 'w') as f:
                f.write(lbl)

print("✓ Done — label files written next to each image")

# Count what was created
for split in ['train', 'valid', 'test']:
    total = 0
    for cls_name in CLASS_MAP:
        d = os.path.join(BASE, split, cls_name)
        if os.path.isdir(d):
            total += len([f for f in os.listdir(d) if f.endswith('.txt')])
    print(f"  [{split}] {total} label files")
