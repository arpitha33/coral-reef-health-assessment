import os
from ultralytics import YOLO
import cv2, numpy as np, matplotlib.pyplot as plt

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")
IMG_DIR = os.path.expanduser("~/coral_project/healthy_samples")  # folder of healthy images
OUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")

os.makedirs(OUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)
CLASSES = {0:"Healthy",1:"Bleached",2:"Dead"}

idx = 1

for fname in os.listdir(IMG_DIR):
    if not fname.lower().endswith(('.jpg','.png')):
        continue

    path = os.path.join(IMG_DIR, fname)
    results = model(path, imgsz=640, conf=0.25, verbose=False)[0]

    if results.boxes is None or len(results.boxes)==0:
        continue

    best = results.boxes.conf.argmax()
    cls = int(results.boxes.cls[best])
    conf = float(results.boxes.conf[best])

    # only healthy
    if cls != 0 or conf < 0.6:
        continue

    img = cv2.imread(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H,W = img.shape[:2]

    box = results.boxes[best]
    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())

    heatmap = np.zeros((H,W), dtype=np.float32)
    cx, cy = (x1+x2)//2, (y1+y2)//2

    for y in range(H):
        for x in range(W):
            heatmap[y,x] = np.exp(-((x-cx)**2 + (y-cy)**2)/(2*(0.2*W)**2))

    heatmap /= heatmap.max()

    hm = cv2.applyColorMap((heatmap*255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img_rgb, 0.6, hm, 0.5, 0)

    cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,0),3)

    plt.figure(figsize=(6,5))
    plt.imshow(overlay)
    plt.axis('off')

    out = os.path.join(OUT_DIR, f"healthy_{idx}.png")
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()

    print("✓ saved:", out)
    idx += 1

print("Done")

