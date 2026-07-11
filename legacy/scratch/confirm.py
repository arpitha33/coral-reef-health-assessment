import os

FINAL = os.path.expanduser("~/coral_project/dataset/v1/final")
splits = {s: len(os.listdir(os.path.join(FINAL, s, 'images')))
          for s in ['train', 'val', 'test']}
total = sum(splits.values())
for s, n in splits.items():
    print(f"  {s:6s}: {n:6d} images  ({n/total*100:.1f}%)")
print(f"  {'total':6s}: {total:6d} images")

