import os, glob

SRC = os.path.expanduser("~/coral_project/dataset/v1/ANNOTATIONS/annotations/Classification of Corals.v3-annotation_w-augmentation-prepro.yolov8")
conv = 0

for split in ['train', 'valid', 'test']:
    label_dir = os.path.join(SRC, split, 'labels')
    if not os.path.isdir(label_dir): continue
    for txt in glob.glob(f"{label_dir}/*.txt"):
        with open(txt) as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5: continue
            # segmentation has many points, convert to bbox
            cls = parts[0]
            coords = list(map(float, parts[1:]))
            xs = coords[0::2]
            ys = coords[1::2]
            cx = (min(xs) + max(xs)) / 2
            cy = (min(ys) + max(ys)) / 2
            w  = max(xs) - min(xs)
            h  = max(ys) - min(ys)
            new_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        with open(txt, 'w') as f:
            f.writelines(new_lines)
        conv += 1

print(f"✓ Converted {conv} label files")
