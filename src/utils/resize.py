import cv2, os, glob

FRAMES = os.path.expanduser('~/coral_project/VIDEO/frames')
imgs = glob.glob(f'{FRAMES}/**/*.jpg', recursive=True)
ok, skip = 0, []

for p in imgs:
    try:
        img = cv2.imread(p)
        if img is None: raise ValueError()
        if img.shape[:2] != (640, 640):
            cv2.imwrite(p, cv2.resize(img, (640, 640)))
        ok += 1
    except:
        skip.append(p)

print(f"✓ Processed {ok} frames  Skipped {len(skip)}")
