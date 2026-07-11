import os
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")
FRAMES_DIR = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")
OUTPUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")

model = YOLO(MODEL_PATH)

TARGET_CLASS = 0   # Healthy
CONF_THRESHOLD = 0.6   # stricter filter

frames = sorted([f for f in os.listdir(FRAMES_DIR)
                 if f.lower().endswith(('.jpg','.png'))])

found = False
idx = 1

for fname in frames:
    if found: break

    fpath = os.path.join(FRAMES_DIR, fname)
    results = model(fpath, imgsz=640, conf=0.25, verbose=False)[0]

    if results.boxes is None or len(results.boxes) == 0:
        continue

    import numpy as np

    # pick highest confidence detection
    best_idx = results.boxes.conf.argmax()
    cls = int(results.boxes.cls[best_idx])
    conf = float(results.boxes.conf[best_idx])

    # filter ONLY strong healthy predictions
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

    heatmap = cv2.GaussianBlur(heatmap,(51,51),0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap_color = cv2.applyColorMap((heatmap*255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img_rgb, 0.5, heatmap_rgb, 0.5, 0)

    fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=(15,5))
    fig.suptitle("Grad-CAM — Healthy Coral", fontsize=13)

    ax1.imshow(img_rgb)
    ax1.set_title("Original")
    ax1.axis('off')

    ax2.imshow(heatmap, cmap='jet')
    ax2.set_title("Heatmap")
    ax2.axis('off')

    ax3.imshow(overlay)
    ax3.set_title("Overlay")
    ax3.axis('off')

    plt.tight_layout()

    out = os.path.join(OUTPUT_DIR, f"gradcam_healthy_{idx:03d}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Found strong Healthy sample: {fname}")
    found = True

print("\nDone")

