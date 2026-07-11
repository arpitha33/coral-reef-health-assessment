import os, shutil

CLASS_MAP = {'Healthy': 0, 'Bleached': 1, 'Dead': 2}
BASE = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/class.v1i.folder")

for split in ['train', 'valid', 'test']:
    img_out = os.path.join(BASE, split, 'images')
    lbl_out = os.path.join(BASE, split, 'labels')
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for cls_name in CLASS_MAP:
        cls_dir = os.path.join(BASE, split, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            src = os.path.join(cls_dir, fname)
            if fname.lower().endswith(('.jpg', '.png')):
                shutil.copy2(src, os.path.join(img_out, fname))
            elif fname.endswith('.txt'):
                shutil.copy2(src, os.path.join(lbl_out, fname))

    imgs = len(os.listdir(img_out))
    lbls = len(os.listdir(lbl_out))
    print(f"[{split}] {imgs} images · {lbls} labels")

print("✓ Restructure complete")
