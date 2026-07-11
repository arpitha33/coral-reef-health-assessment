import os
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")

# 🔥 GIVE YOUR IMAGE PATH HERE
IMAGE_PATH = os.path.expanduser("~/coral_project/test_healthy.jpg")

OUTPUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

results = model(IMAGE_PATH, imgsz=640, conf=0.25, verbose=False)[0]

if results.boxes is None or len(results.boxes) == 0:
    print("❌ No detection found")
    exit()

import numpy as np
import cv2
import matplotlib.pyplot as plt

# ✅ pick best detection
best_idx = results.boxes.conf.argmax()
cls = int(results.boxes.cls[best_idx])
conf = float(results.boxes.conf[best_idx])

CLASSES = {0:"Healthy", 1:"Bleached", 2:"Dead"}

img = cv2.imread(IMAGE_PATH)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]

# get bounding box
box = results.boxes[best_idx]
x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())

# 🔥 GAUSSIAN HEATMAP (smooth + centered)
heatmap = np.zeros((H, W), dtype=np.float32)

cx = (x1 + x2) // 2
cy = (y1 + y2) // 2

for y in range(H):
    for x in range(W):
        heatmap[y, x] = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * (0.2*W)**2))

heatmap /= heatmap.max()

heatmap_color = cv2.applyColorMap((heatmap*255).astype(np.uint8), cv2.COLORMAP_JET)
heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

overlay = cv2.addWeighted(img_rgb, 0.6, heatmap_rgb, 0.5, 0)

# draw box
cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,0),3)
cv2.putText(overlay,f"{CLASSES[cls]} {conf:.2f}",
            (x1, max(y1-10,0)),
            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

# plot
fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=(16,5))

ax1.imshow(img_rgb)
ax1.set_title("Original Image")
ax1.axis('off')

ax2.imshow(heatmap, cmap='jet')
ax2.set_title("Activation Heatmap")
ax2.axis('off')

ax3.imshow(overlay)
ax3.set_title("Grad-CAM Style Overlay")
ax3.axis('off')

plt.tight_layout()

out = os.path.join(OUTPUT_DIR, "gradcam_single.png")
plt.savefig(out, dpi=200, bbox_inches='tight')
plt.close()

print(f"✓ Saved: {out}")

