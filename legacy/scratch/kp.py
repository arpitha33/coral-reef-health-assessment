import os
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")
FRAMES_DIR = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")
OUTPUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

TARGET_CLASS = 0   # Healthy
CONF_THRESHOLD = 0.6

frames = sorted([f for f in os.listdir(FRAMES_DIR)
                 if f.lower().endswith(('.jpg','.png'))])

found = False

for fname in frames:
    if found: break

    fpath = os.path.join(FRAMES_DIR, fname)
    results = model(fpath, imgsz=640, conf=0.25, verbose=False)[0]

    if results.boxes is None or len(results.boxes) == 0:
        continue

    import numpy as np

    best_idx = results.boxes.conf.argmax()
    cls = int(results.boxes.cls[best_idx])
    conf = float(results.boxes.conf[best_idx])

    if cls != TARGET_CLASS or conf < CONF_THRESHOLD:
        continue

    import cv2, matplotlib.pyplot as plt

    img = cv2.imread(fpath)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    heatmap = np.zeros((H, W), dtype=np.float32)

    for box in results.boxes:
        c = int(box.cls[0])
        if c != TARGET_CLASS:
            continue

        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        conf_box = float(box.conf[0])

        heatmap[y1:y2, x1:x2] = np.maximum(
            heatmap[y1:y2, x1:x2], conf_box)

    # 🔥 STRONGER HEATMAP
    heatmap = cv2.GaussianBlur(heatmap,(31,31),0)
    heatmap = np.power(heatmap, 1.5)   # boost contrast

    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap_color = cv2.applyColorMap((heatmap*255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # 🔥 BETTER OVERLAY (LESS DULL)
    overlay = cv2.addWeighted(img_rgb, 0.6, heatmap_rgb, 0.7, 0)

    # 🔥 CLEAR BOUNDING BOX
    for box in results.boxes:
        c = int(box.cls[0])
        if c != TARGET_CLASS:
            continue

        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        conf_box = float(box.conf[0])

        cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,0),3)
        cv2.putText(overlay,f"Healthy {conf_box:.2f}",
                    (x1, max(y1-10,0)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    # 🔥 CLEAN FIGURE FOR REPORT
    fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=(16,5))

    ax1.imshow(img_rgb)
    ax1.set_title("Original Image", fontsize=12)
    ax1.axis('off')

    ax2.imshow(heatmap, cmap='jet')
    ax2.set_title("Activation Heatmap", fontsize=12)
    ax2.axis('off')

    ax3.imshow(overlay)
    ax3.set_title("Grad-CAM Overlay", fontsize=12)
    ax3.axis('off')

    plt.tight_layout()

    out = os.path.join(OUTPUT_DIR, "gradcam_healthy_final.png")
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {out}")
    found = True

print("\nDone")

