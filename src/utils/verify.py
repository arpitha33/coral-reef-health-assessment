import os
from collections import Counter

FINAL = os.path.expanduser("~/coral_project/dataset/v1/final")
CLS = {0:'Healthy', 1:'Bleached', 2:'Dead'}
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

total = sum(cnt.values())
for cls_id, name in CLS.items():
    n = cnt[cls_id]
    print(f"  {name:10s}  {n:6d}  ({n/total*100:.1f}%)")
print(f"  Total boxes: {total}")

