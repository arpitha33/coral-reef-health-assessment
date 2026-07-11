import os, shutil, random

ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")

# These two sources had no val/test — fix them
RESPLIT = [
    "Coral-pathology.v2i.yolov8",
    "Kaggle/coral-health-detection.yolov8",
]

random.seed(42)  # reproducible split

for ds in RESPLIT:
    idir = os.path.join(ANN, ds, "train", "images")
    ldir = os.path.join(ANN, ds, "train", "labels")
    if not os.path.isdir(idir):
        print(f"❌ Not found: {idir}"); continue

    imgs = sorted([f for f in os.listdir(idir)
                   if f.lower().endswith(('.jpg','.png'))
                   and 'Zone' not in f])
    random.shuffle(imgs)

    n = len(imgs)
    val_end  = int(n * 0.15)
    test_end = int(n * 0.30)  # 15% val + 15% test

    val_imgs  = imgs[:val_end]
    test_imgs = imgs[val_end:test_end]
    # train stays as remaining 70%

    for split, flist in [("valid", val_imgs), ("test", test_imgs)]:
        os.makedirs(os.path.join(ANN, ds, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(ANN, ds, split, "labels"), exist_ok=True)
        for f in flist:
            # Move from train → split
            shutil.move(os.path.join(idir, f),
                        os.path.join(ANN, ds, split, "images", f))
            lf = os.path.splitext(f)[0] + '.txt'
            lsrc = os.path.join(ldir, lf)
            if os.path.exists(lsrc):
                shutil.move(lsrc,
                            os.path.join(ANN, ds, split, "labels", lf))

    remaining = len([f for f in os.listdir(idir)
                     if f.lower().endswith(('.jpg','.png'))])
    print(f"✅ {ds}")
    print(f"   train:{remaining}  val:{len(val_imgs)}  test:{len(test_imgs)}")

print("\nDone. Now re-run:")
print("  rm -rf ~/coral_project/dataset/v1/final/")
print("  python3 ~/coral_project/step22.py")
print("  python3 ~/coral_project/step23.py")

