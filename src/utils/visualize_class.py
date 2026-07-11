import cv2, os, random
import matplotlib.pyplot as plt

BASE = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/class.v1i.folder/train")
idir = os.path.join(BASE, 'images')
ldir = os.path.join(BASE, 'labels')

COLORS = {0:(0,200,80), 1:(255,180,0), 2:(220,50,50)}
NAMES  = {0:'Healthy', 1:'Bleached', 2:'Dead'}

imgs = [f for f in os.listdir(idir) if f.endswith('.jpg') or f.endswith('.png')]
sample = random.sample(imgs, min(6, len(imgs)))

fig, axes = plt.subplots(2, 3, figsize=(14,8))
axes = axes.flatten()

for ax, fname in zip(axes, sample):
    img = cv2.cvtColor(cv2.imread(os.path.join(idir, fname)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    lpath = os.path.join(ldir, fname.replace('.jpg','.txt').replace('.png','.txt'))
    if os.path.exists(lpath):
        with open(lpath) as f:
            for line in f:
                p = line.strip().split()
                if len(p) != 5: continue
                cls = int(p[0])
                cx,cy,bw,bh = map(float, p[1:])
                x1 = int((cx - bw/2) * W)
                y1 = int((cy - bh/2) * H)
                x2 = int((cx + bw/2) * W)
                y2 = int((cy + bh/2) * H)
                cv2.rectangle(img,(x1,y1),(x2,y2),COLORS[cls],3)
                cv2.putText(img, NAMES[cls],(x1,max(y1-8,0)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,COLORS[cls],2)
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(fname[:20], fontsize=8)

plt.tight_layout()
plt.savefig('class_check.png', dpi=120)
print("✓ Saved to class_check.png — open it to visually verify")
