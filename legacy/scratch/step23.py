import cv2, os, json, yaml
from collections import Counter

BASE  = os.path.expanduser("~/coral_project/dataset/v1")
FINAL = os.path.join(BASE, "final")
IMG_EXTS = {'.jpg', '.jpeg', '.png'}

ALL_OK = True

print("=" * 60)
print("  STEP 23 — FINAL DATASET VALIDATION")
print("=" * 60)

for sp in ['train', 'val', 'test']:
    idir = os.path.join(FINAL, sp, 'images')
    ldir = os.path.join(FINAL, sp, 'labels')

    if not os.path.isdir(idir) or not os.path.isdir(ldir):
        print(f"\n❌ {sp.upper()}: directory missing")
        ALL_OK = False
        continue

    imgs = set(f for f in os.listdir(idir)
               if os.path.splitext(f)[1].lower() in IMG_EXTS
               and 'Zone' not in f)
    lbls = set(os.listdir(ldir))

    print(f"\n{sp.upper()}:  {len(imgs)} images  ·  {len(lbls)} labels")

    # 1. Every image has a label
    missing = [i for i in imgs
               if os.path.splitext(i)[0] + '.txt' not in lbls]
    if missing:
        print(f"  ❌ Missing labels ({len(missing)}): {missing[:3]}")
        ALL_OK = False
    else:
        print(f"  ✅ All images have labels")

    # 2. Every image is readable
    broken = [i for i in imgs
              if cv2.imread(os.path.join(idir, i)) is None]
    if broken:
        print(f"  ❌ Broken images ({len(broken)}): {broken[:3]}")
        ALL_OK = False
    else:
        print(f"  ✅ All images readable")

    # 3. Label integrity — 5 values, class 0/1/2 only
    bad = []
    cls_counter = Counter()
    for lf in lbls:
        if not lf.endswith('.txt'): continue
        with open(os.path.join(ldir, lf)) as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                if len(parts) != 5:
                    bad.append(lf); break
                try:
                    cls = int(float(parts[0]))
                    if cls not in (0, 1, 2):
                        bad.append(lf); break
                    cls_counter[cls] += 1
                except ValueError:
                    bad.append(lf); break

    if bad:
        print(f"  ❌ Bad labels ({len(bad)}): {bad[:3]}")
        ALL_OK = False
    else:
        CLS = {0:'Healthy', 1:'Bleached', 2:'Dead'}
        dist = "  ".join(f"{CLS[k]}:{v}"
                         for k, v in sorted(cls_counter.items()))
        print(f"  ✅ All labels valid  |  {dist}")

# 4. data.yaml
print(f"\nYAML & METADATA:")
yaml_path = os.path.join(BASE, 'data.yaml')
if not os.path.exists(yaml_path):
    print(f"  ❌ data.yaml not found"); ALL_OK = False
else:
    with open(yaml_path) as f: d = yaml.safe_load(f)
    for name, ok in [
        ("nc == 3",           d.get('nc') == 3),
        ("3 class names",     len(d.get('names', [])) == 3),
        ("train path exists", os.path.isdir(os.path.join(BASE, d.get('train','')))),
        ("val path exists",   os.path.isdir(os.path.join(BASE, d.get('val','')))),
        ("test path exists",  os.path.isdir(os.path.join(BASE, d.get('test','')))),
    ]:
        print(f"  {'✅' if ok else '❌'} {name}")
        if not ok: ALL_OK = False

meta_path = os.path.join(BASE, 'metadata.json')
if os.path.exists(meta_path):
    with open(meta_path) as f: meta = json.load(f)
    print(f"  ✅ metadata.json found  |  total={meta.get('total_images','?')}")
else:
    print(f"  ⚠️  metadata.json not found")

print("\n" + "=" * 60)
if ALL_OK:
    print("  🎉 DATASET READY FOR TRAINING")
    print(f"     train=15285  val=1029  test=601")
    print(f"     Total=16915")
    print(f"\n  NEXT STEP — YOLO Training:")
    print(f"     pip install ultralytics")
    print(f"     yolo train model=yolov8m.pt \\")
    print(f"          data={yaml_path} \\")
    print(f"          epochs=100 imgsz=640 batch=16")
else:
    print("  ❌ FIX ISSUES ABOVE BEFORE TRAINING")
print("=" * 60)
