import os

ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/video_frames_split")

REMAP  = {1: 1, 2: 2, 3: 0}
DELETE = {0}

fixed = 0
deleted_lines = 0
emptied = 0

for sp in ['train','val','test']:
    ld = os.path.join(ANN, sp, 'labels')
    if not os.path.isdir(ld): continue
    for lf in os.listdir(ld):
        if not lf.endswith('.txt'): continue
        lpath = os.path.join(ld, lf)
        with open(lpath) as f:
            lines = f.readlines()
        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if not parts or len(parts) != 5: continue
            try:
                cls = int(float(parts[0]))  # handles both '2' and '2.0'
            except ValueError:
                continue
            if cls in DELETE:
                deleted_lines += 1
                changed = True
                continue
            new_cls = REMAP.get(cls, cls)
            if new_cls != cls:
                changed = True
            new_lines.append(f"{new_cls} {' '.join(parts[1:])}\n")
        if changed:
            with open(lpath, 'w') as f:
                f.writelines(new_lines)
            fixed += 1
            if not new_lines:
                emptied += 1

print(f"Fixed:         {fixed} label files")
print(f"Deleted lines: {deleted_lines} (garbage class 0)")
print(f"Emptied files: {emptied}")
print("✅ Done — class 3→0, class 0 deleted")

