import os, cv2, torch
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")
FRAMES_DIR = os.path.expanduser("~/coral_project/dataset/v1/final/val/images")
OUTPUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
COLORS  = {0: (0,200,80), 1: (255,180,0), 2: (220,50,50)}

# ── load model ────────────────────────────────────────────────────────────────
model = YOLO(MODEL_PATH)
print("✓ YOLOv8 loaded")

# ── get frames ────────────────────────────────────────────────────────────────
frames = sorted([f for f in os.listdir(FRAMES_DIR)
                 if f.lower().endswith(('.jpg','.png'))])[:6]
print(f"Processing {len(frames)} frames...\n")

for idx, fname in enumerate(frames):
    fpath = os.path.join(FRAMES_DIR, fname)
    img   = cv2.imread(fpath)
    if img is None: continue
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W    = img.shape[:2]

    # ── run inference ─────────────────────────────────────────────────────────
    results = model(fpath, imgsz=640, conf=0.25, verbose=False)[0]
    boxes   = results.boxes

    # ── build heatmap from all detections ─────────────────────────────────────
    heatmap = np.zeros((H, W), dtype=np.float32)
    det_info = []

    if boxes is not None and len(boxes):
        for box in boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            # fill detection region with confidence score
            x1c,y1c = max(0,x1), max(0,y1)
            x2c,y2c = min(W,x2), min(H,y2)
            heatmap[y1c:y2c, x1c:x2c] = np.maximum(
                heatmap[y1c:y2c, x1c:x2c], conf)
            det_info.append((x1,y1,x2,y2,cls,conf))

    # ── gaussian blur to smooth heatmap ───────────────────────────────────────
    heatmap = cv2.GaussianBlur(heatmap, (51,51), 0)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    # ── colormap overlay ──────────────────────────────────────────────────────
    heatmap_color = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb   = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay       = cv2.addWeighted(img_rgb, 0.5, heatmap_rgb, 0.5, 0)

    # ── draw boxes on overlay ─────────────────────────────────────────────────
    for (x1,y1,x2,y2,cls,conf) in det_info:
        col = COLORS[cls]
        cv2.rectangle(overlay, (x1,y1), (x2,y2), col, 2)
        label = f"{CLASSES[cls]} {conf:.2f}"
        cv2.putText(overlay, label, (x1, max(y1-6,0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

    # ── plot ──────────────────────────────────────────────────────────────────
    n_det = len(det_info)
    top_cls = CLASSES[det_info[0][4]] if n_det else "No detection"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Sample {idx+1} — {n_det} detection(s) — top: {top_cls}",
                 fontsize=13)

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original frame"); axes[0].axis('off')

    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title("Activation heatmap"); axes[1].axis('off')

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay + detections"); axes[2].axis('off')

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"gradcam_{idx:03d}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ gradcam_{idx:03d}.png  |  {n_det} detections  |  {top_cls}")

print(f"\n✓ Done — {OUTPUT_DIR}")
