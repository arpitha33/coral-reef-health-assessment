import os
from collections import Counter

FINAL = os.path.expanduser("~/coral_project/dataset/v1/final")
cnt = Counter()

for sp in ['train','val','test']:
    ld = os.path.join(FINAL, sp, 'labels')
    for lf in os.listdir(ld):
        if not lf.endswith('.txt'): continue
        with open(os.path.join(ld, lf)) as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts)==5:
                    try: cnt[int(parts[0])] += 1
                    except: pass

print("All class IDs found:")
for cls_id, n in sorted(cnt.items()):
    print(f"  class {cls_id}: {n} boxes")

