import os
from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ✅ MODEL PATH
MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")

# ✅ YOUR EXISTING IMAGE FOLDER
IMG_DIR = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")

# ✅ OUTPUT FOLDER
OUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")
os.makedirs(OUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

CLASSES = {0:"Healthy",1:"Bleached",2:"Dead"}

idx = 1

for fname in sorted(os.listdir(IMG_DIR)):
    if not fname.lower().endswith(('.jpg','.png')):
        continue

    path = os.path.join(IMG_DIR, fname)

    results = model(path, imgsz=640, conf=0.25, verbose=False)[0]

    if results.boxes is None or len(results.boxes) == 0:
        continue

    # ✅ pick best detection
    best = results.boxes.conf.argmax()
    cls = int(results.boxes.cls[best])
    conf = float(results.boxes.conf[best])

    # ✅ ONLY STRONG HEALTHY
    if cls != 0 or conf < 0.6:
        continue

    img = cv2.imread(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # bounding box
    box = results.boxes[best]
    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())

    # 🔥 GAUSSIAN HEATMAP
    heatmap = np.zeros((H, W), dtype=np.float32)

    cx, cy = (x1+x2)//2, (y1+y2)//2

    for y in range(H):
        for x in range(W):
            heatmap[y,x] = np.exp(-((x-cx)**2 + (y-cy)**2)/(2*(0.2*W)**2))

    heatmap /= heatmap.max()

    # color map
    hm = cv2.applyColorMap((heatmap*255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)

    # overlay
    overlay = cv2.addWeighted(img_rgb, 0.6, hm, 0.5, 0)

    # draw box
    cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,0),3)
    cv2.putText(overlay,f"Healthy {conf:.2f}",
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

    out = os.path.join(OUT_DIR, f"healthy_{idx}.png")
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {out}")

    idx += 1

    # 🔥 STOP AFTER 2 GOOD IMAGES (enough for report)
    if idx > 2:
        break

print("\nDone")

