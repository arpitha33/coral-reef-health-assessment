"""
gradcam_fixed.py
EigenCAM on YOLOv8s backbone layer 8 (C2f block).
Picks one confirmed Healthy, Bleached, Dead image from test set
using YOLO label files to filter by class.

Install: pip install grad-cam ultralytics
Run:     python gradcam_fixed.py
"""

import os, cv2, torch
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.expanduser("~/coral_project/model/best.pt")
IMAGES_DIR  = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")
LABELS_DIR  = os.path.expanduser("~/coral_project/dataset/v1/final/test/labels")
OUTPUT_DIR  = os.path.expanduser("~/coral_project/gradcam_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES      = {0: "Healthy", 1: "Bleached", 2: "Dead"}
COLORS       = {0: (0, 200, 80), 1: (255, 180, 0), 2: (220, 50, 50)}
TARGET_CLASS = {0: None, 1: None, 2: None}   # will store one image per class
# Hardcoded dead coral image — visually confirmed
TARGET_CLASS[2] = os.path.expanduser(
    "~/coral_project/dataset/v1/final/test/images/1-54-_jpg.rf.9cd921906e47df170746610da56de162.jpg")

# ── Step 1: find one image per class from label files ─────────────────────────
print("Scanning label files for one image per class...")
for fname in sorted(os.listdir(LABELS_DIR)):
    if not fname.endswith(".txt"):
        continue
    if all(v is not None for v in TARGET_CLASS.values()):
        break  # found all 3 classes

    label_path = os.path.join(LABELS_DIR, fname)
    with open(label_path) as f:
        lines = f.readlines()

    if not lines:
        continue

    # Skip empty lines, find first valid annotation
    cls_id = None
    for line in lines:
        parts = line.strip().split()
        if parts:
            cls_id = int(parts[0])
            break
    if cls_id is None:
        continue
    if cls_id not in TARGET_CLASS:
        continue
    if TARGET_CLASS[cls_id] is not None:
        continue  # already have one for this class

    # Find matching image file
    stem = os.path.splitext(fname)[0]
    img_file = None
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = os.path.join(IMAGES_DIR, stem + ext)
        if os.path.exists(candidate):
            img_file = candidate
            break

    if img_file:
        TARGET_CLASS[cls_id] = img_file
        print(f"  ✓ Class {CLASSES[cls_id]}: {os.path.basename(img_file)}")

missing = [CLASSES[c] for c, v in TARGET_CLASS.items() if v is None]
if missing:
    print(f"  ⚠ Could not find images for: {missing}")
    print("    Will run on first 3 images from the folder instead.")
    # fallback: just use first 3 images
    all_imgs = sorted([f for f in os.listdir(IMAGES_DIR)
                       if f.lower().endswith(('.jpg','.jpeg','.png'))])[:3]
    for i, (cls_id, img_file) in enumerate(TARGET_CLASS.items()):
        if img_file is None and i < len(all_imgs):
            TARGET_CLASS[cls_id] = os.path.join(IMAGES_DIR, all_imgs[i])

# ── Load model ────────────────────────────────────────────────────────────────
yolo     = YOLO(MODEL_PATH)
yolo_nn  = yolo.model
yolo_nn.eval()
print("\n✓ YOLOv8s loaded")

# ── EigenCAM wrapper ──────────────────────────────────────────────────────────
class YOLOWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        preds = self.model(x)
        out   = preds[0] if isinstance(preds, (list, tuple)) else preds
        return out[:, 4:, :].sum(dim=-1)   # [B, nc]

wrapped       = YOLOWrapper(yolo_nn)
target_layers = [yolo_nn.model[8]]         # deepest backbone C2f, 512ch
eigen_cam     = EigenCAM(wrapped, target_layers)
print("✓ EigenCAM initialized on backbone layer 8\n")

# ── Helper: EigenCAM on crop ──────────────────────────────────────────────────
def get_eigencam(crop_rgb):
    h, w        = crop_rgb.shape[:2]
    resized     = cv2.resize(crop_rgb, (640, 640))
    crop_float  = resized.astype(np.float32) / 255.0
    tensor      = torch.from_numpy(
                    resized.transpose(2,0,1)).float().unsqueeze(0) / 255.0
    grayscale   = eigen_cam(input_tensor=tensor)[0]   # [640,640] 0-1
    overlay_640 = show_cam_on_image(crop_float, grayscale, use_rgb=True)
    overlay     = cv2.resize(overlay_640, (w, h))
    cam_resized = cv2.resize(grayscale, (w, h))
    return overlay, cam_resized

# ── Process one image per class ───────────────────────────────────────────────
for true_cls, fpath in TARGET_CLASS.items():
    if fpath is None:
        continue

    fname   = os.path.basename(fpath)
    img     = cv2.imread(fpath)
    if img is None:
        print(f"  ✗ Could not read {fname}")
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W    = img.shape[:2]

    # ── YOLO detection ────────────────────────────────────────────────────────
    with torch.no_grad():
        results = yolo(fpath, imgsz=640, conf=0.15, verbose=False)[0]
    boxes = results.boxes

    if boxes is None or len(boxes) == 0:
        print(f"  ✗ {CLASSES[true_cls]}: no detection in {fname}")
        continue

    # Pick highest-confidence detection
    confs    = boxes.conf.cpu().numpy()
    best_i   = int(np.argmax(confs))
    x1,y1,x2,y2 = map(int, boxes.xyxy[best_i].tolist())
    det_cls  = int(boxes.cls[best_i])
    det_conf = float(confs[best_i])

    x1c = max(0,x1); y1c = max(0,y1)
    x2c = min(W,x2); y2c = min(H,y2)
    crop = img_rgb[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        continue

    # ── EigenCAM ──────────────────────────────────────────────────────────────
    cam_overlay, cam_gray = get_eigencam(crop)

    # Paste back into full frame
    full_overlay = img_rgb.copy()
    full_overlay[y1c:y2c, x1c:x2c] = cv2.resize(
        cam_overlay, (x2c-x1c, y2c-y1c))
    col = COLORS[det_cls]
    cv2.rectangle(full_overlay, (x1,y1), (x2,y2), col, 2)
    label = f"{CLASSES[det_cls]} {det_conf:.2f}"
    cv2.putText(full_overlay, label, (x1, max(y1-8,0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    # ── Plot ──────────────────────────────────────────────────────────────────
    correct = "✓" if det_cls == true_cls else "✗"
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor('#0a1628')
    fig.suptitle(
        f"True: {CLASSES[true_cls]}  |  Detected: {CLASSES[det_cls]} ({det_conf:.2f}) {correct}",
        fontsize=12, fontweight='bold', color='white')

    panels = [
        (img_rgb,      "Original frame",       None),
        (crop,         "Detected coral crop",   None),
        (cam_gray,     "EigenCAM activation",   'jet'),
        (full_overlay, "Overlay on full frame", None),
    ]
    for ax, (img_p, title, cmap) in zip(axes, panels):
        ax.imshow(img_p, cmap=cmap)
        ax.set_title(title, color='#94a3b8', fontsize=9)
        ax.axis('off')
        ax.set_facecolor('#112240')

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR,
                       f"eigencam_{CLASSES[true_cls].lower()}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0a1628')
    plt.close()
    print(f"  ✓ Saved: {os.path.basename(out)}  |  "
          f"True={CLASSES[true_cls]} Detected={CLASSES[det_cls]} ({det_conf:.2f}) {correct}")

print(f"\n✓ Done — outputs in {OUTPUT_DIR}")
print("  Files: eigencam_healthy.png | eigencam_bleached.png | eigencam_dead.png")
