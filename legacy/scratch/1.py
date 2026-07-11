import os

FINAL = os.path.expanduser("~/coral_project/dataset/v1/final")
bad_files = [
    'train/labels/Coral-pathol_train_9_jpg.rf.GA7OQ1gupXodKvl31TX2.txt',
    'val/labels/Coral-pathol_train_342_png_jpg.rf.BkrhCLvBekOHKBdTzPLE.txt',
    'test/labels/kgl_D_121_png.rf.gFjAgY2rU1zQBE54qQk2.txt',
]

for f in bad_files:
    path = os.path.join(FINAL, f)
    print(f"\n--- {f} ---")
    with open(path) as fp:
        content = fp.read()
    print(repr(content[:300]))

