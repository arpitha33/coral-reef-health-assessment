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
            if not parts or len(parts) != 5:
                changed = True
                continue
            try:
                cls = int(float(parts[0]))
                if cls not in (0, 1, 2):
                    changed = True
                    continue
                new_line = f"{cls} {' '.join(parts[1:])}\n"
                if new_line != line: changed = True
                new_lines.append(new_line)
            except ValueError:
                changed = True
                continue
        if changed:
            with open(lpath, 'w') as f:
                f.writelines(new_lines)
            fixed += 1

print(f"Fixed: {fixed} label files")
print("✅ Done")

