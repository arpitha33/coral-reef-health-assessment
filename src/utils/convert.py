import os

FINAL = os.path.expanduser("~/coral_project/dataset/v1/final")
fixed = 0

for sp in ['train', 'val', 'test']:
    ldir = os.path.join(FINAL, sp, 'labels')
    for lf in os.listdir(ldir):
        if not lf.endswith('.txt'): continue
        lpath = os.path.join(ldir, lf)
        with open(lpath) as f:
            lines = f.readlines()
        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if not parts: continue
            try:
                cls = int(float(parts[0]))
                if cls not in (0, 1, 2):
                    changed = True
                    continue
                coords = list(map(float, parts[1:]))
                if len(coords) == 4:
                    # Already bbox format — keep as-is
                    new_lines.append(f"{cls} {' '.join(f'{v:.6f}' for v in coords)}\n")
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    # Segmentation polygon — convert to bbox
                    xs = coords[0::2]
                    ys = coords[1::2]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    cx = (x_min + x_max) / 2
                    cy = (y_min + y_max) / 2
                    w  = x_max - x_min
                    h  = y_max - y_min
                    # Clamp to [0,1]
                    cx = min(max(cx, 0), 1)
                    cy = min(max(cy, 0), 1)
                    w  = min(max(w,  0), 1)
                    h  = min(max(h,  0), 1)
                    if w > 0.01 and h > 0.01:
                        new_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                    changed = True
                else:
                    # Malformed — skip
                    changed = True
                    continue
            except (ValueError, IndexError):
                changed = True
                continue
        if changed:
            with open(lpath, 'w') as f:
                f.writelines(new_lines)
            fixed += 1

print(f"Fixed: {fixed} label files")
print("✅ Done")

