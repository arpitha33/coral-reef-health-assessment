import os
from collections import defaultdict

FINAL = os.path.expanduser("~/coral_project/dataset/v1/final")
sources = defaultdict(int)

for sp in ['train','val','test']:
    ld = os.path.join(FINAL, sp, 'labels')
    for lf in os.listdir(ld):
        if not lf.endswith('.txt'): continue
        with open(os.path.join(ld, lf)) as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts)==5:
                    try:
                        if int(parts[0]) == 3:
                            sources[sp] += 1
                    except: pass

print("Class 3 boxes by split:")
for sp, n in sources.items():
    print(f"  {sp}: {n} boxes")

# Find which dataset they came from by checking filename patterns
ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")
datasets = [
    "coral.v1i.yolov8",
    "Classification of Corals.v3", 
    "Coral-pathology.v2i.yolov8",
    "Kaggle/coral-health-detection.yolov8",
    "video_frames_split",
]
print("\nChecking source datasets for class 3:")
for ds in datasets:
    count = 0
    for sp in ['train','valid','val','test']:
        ld = os.path.join(ANN, ds, sp, 'labels')
        if not os.path.isdir(ld): continue
        for lf in os.listdir(ld):
            if not lf.endswith('.txt'): continue
            with open(os.path.join(ld, lf)) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and len(parts)==5:
                        try:
                            if int(parts[0]) == 3:
                                count += 1
                        except: pass
    if count:
        print(f"  ❌ {ds}: {count} class 3 boxes")
    else:
        print(f"  ✅ {ds}: clean")

