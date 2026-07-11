import os

BASE = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/Coral-pathology.v2i.yolov8")

converted, skipped = 0, 0

for split in ['train', 'valid', 'test']:
    lbl_dir = os.path.join(BASE, split, 'labels')
    if not os.path.isdir(lbl_dir):
        continue
    for fname in os.listdir(lbl_dir):
        if not fname.endswith('.txt') or 'README' in fname:
            continue
        fpath = os.path.join(lbl_dir, fname)
        new_lines = []
        changed = False
        with open(fpath) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) == 5:
                    # Already bounding box format
                    new_lines.append(line.strip())
                elif len(parts) > 5:
                    # Segmentation format — convert to bounding box
                    cls_id = parts[0]
                    coords = list(map(float, parts[1:]))
                    xs = coords[0::2]
                    ys = coords[1::2]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    cx = (x_min + x_max) / 2
                    cy = (y_min + y_max) / 2
                    w  = x_max - x_min
                    h  = y_max - y_min
                    new_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    changed = True
        with open(fpath, 'w') as f:
            f.write('\n'.join(new_lines) + '\n')
        if changed:
            converted += 1
        else:
            skipped += 1

print(f"✓ Converted: {converted} files")
print(f"  Already bbox format: {skipped} files")
print(f"  Total processed: {converted + skipped} files")
