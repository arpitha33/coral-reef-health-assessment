import os, shutil

SRC_I = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/video_frames/coral-health-detection-video.yolov8/train/images")
SRC_L = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/video_frames/coral-health-detection-video.yolov8/train/labels")
OUT   = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/video_frames_split")

for sp in ['train','val','test']:
    os.makedirs(os.path.join(OUT, sp, 'images'), exist_ok=True)
    os.makedirs(os.path.join(OUT, sp, 'labels'), exist_ok=True)

def copy(fname, split):
    shutil.copy2(os.path.join(SRC_I, fname), os.path.join(OUT, split, 'images', fname))
    lf = os.path.splitext(fname)[0] + '.txt'
    if os.path.exists(os.path.join(SRC_L, lf)):
        shutil.copy2(os.path.join(SRC_L, lf), os.path.join(OUT, split, 'labels', lf))

frames = sorted([f for f in os.listdir(SRC_I)
                 if f.endswith('.jpg') and 'Zone' not in f])

coralvos = [f for f in frames if f.startswith('coralvos_video')]
other    = [f for f in frames if not f.startswith('coralvos_video')]

# CoralVOS → all train
for f in coralvos:
    copy(f, 'train')

# NOAA/Pramukha → block split
n = len(other)
t = int(n * 0.70)
v = int(n * 0.85)
for f in other[:t]:  copy(f, 'train')
for f in other[t:v]: copy(f, 'val')
for f in other[v:]:  copy(f, 'test')

print(f"CoralVOS  → train: {len(coralvos)}")
print(f"Other     → train: {t}  val: {v-t}  test: {n-v}")
print(f"✅ Done → {OUT}")

