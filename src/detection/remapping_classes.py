import os

# Mapping: old class index → new index (-1 = delete this line)
REMAPS = {
    "Classification of Corals.v3-annotation_w-augmentation-prepro.yolov8": {
        2: 0,  # Healthy Coral → Healthy
        0: 1,  # Bleached Coral → Bleached
        1: 2,  # Dead Coral → Dead
    },
    "Coral-pathology.v2i.yolov8": {
        10: 0,  # Healthy Coral → Healthy
        2:  1,  # Bleached disease → Bleached
        9:  2,  # Dead Coral → Dead
        # everything else gets deleted
    },
    "class.v1i.folder": None,  # no labels, skip
    "coral.v1i.yolov8": {
        3: 0,  # Healthy Coral → Healthy
        1: 1,  # Bleached disease → Bleached
        2: 2,  # Dead Coral → Dead
        # Band disease(0) and White Pox(4) get deleted
    },
}

ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")

for ds_name, remap in REMAPS.items():
    dp = os.path.join(ANN, ds_name)
    if not os.path.isdir(dp):
        print(f"⚠  Not found: {ds_name[:40]}"); continue
    if remap is None:
        print(f"⏭  Skipping {ds_name[:40]} — no labels"); continue

    changed, deleted, skipped = 0, 0, 0
    for root, _, files in os.walk(dp):
        for f in files:
            if not f.endswith('.txt') or 'README' in f: continue
            fp = os.path.join(root, f)
            with open(fp) as lf:
                lines = lf.readlines()
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts: continue
                old_cls = int(parts[0])
                if old_cls not in remap:
                    deleted += 1; continue  # delete this annotation
                new_cls = remap[old_cls]
                new_lines.append(f"{new_cls} {' '.join(parts[1:])}\n")
                changed += 1
            with open(fp, 'w') as lf:
                lf.writelines(new_lines)

    print(f"✅ {ds_name[:45]}")
    print(f"   Remapped: {changed}  Deleted: {deleted}\n")

print("Done. All datasets now use 0=Healthy, 1=Bleached, 2=Dead")
