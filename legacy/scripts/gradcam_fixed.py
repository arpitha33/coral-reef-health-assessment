"""
gradcam_fixed.py
Uses EigenCAM (activation-based) on YOLOv8s backbone layer 8 (deepest C2f).
EigenCAM does NOT require gradient flow — works reliably on YOLOv8s.
Applied on detected coral CROP only, not the full frame.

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
FRAMES_DIR = os.path.expanduser("~/coral_project/dataset/v1/final/val/images/healthy")
OUTPUT_DIR  = os.path.expanduser("~/coral_project/gradcam_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
COLORS  = {0: (0, 200, 80), 1: (255, 180, 0), 2: (220, 50, 50)}

# ── Load model ────────────────────────────────────────────────────────────────
yolo = YOLO(MODEL_PATH)
yolo_nn = yolo.model
yolo_nn.eval()
print("✓ YOLOv8s loaded")

# ── EigenCAM wrapper ──────────────────────────────────────────────────────────
# EigenCAM needs the model to return a tensor, not a list.
# We wrap to return class score logits as a 2D tensor [B, nc].
class YOLOWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        out   = preds[0] if isinstance(preds, (list, tuple)) else preds
        # out: [B, 4+nc, num_anchors] — return class scores summed over anchors
        return out[:, 4:, :].sum(dim=-1)   # [B, nc]

wrapped = YOLOWrapper(yolo_nn)

# Target: layer 8 = deepest backbone C2f block (512 channels, 20×20 spatial)
target_layers = [yolo_nn.model[8]]
eigen_cam     = EigenCAM(wrapped, target_layers)
print("✓ EigenCAM initialized on backbone layer 8 (C2f, 512ch)")

# ── Helper: run EigenCAM on a crop ───────────────────────────────────────────
def get_eigencam(crop_rgb):
    """
    crop_rgb: H×W×3 uint8 numpy array (RGB)
    Returns: heatmap overlay (H×W×3 uint8) and grayscale cam (H×W float32 0-1)
    """
    h, w = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb, (640, 640))

    # Normalise to float [0,1] for show_cam_on_image
    crop_float = resized.astype(np.float32) / 255.0

    # Tensor [1, 3, 640, 640]
    tensor = torch.from_numpy(
        resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0

    # Run EigenCAM
    grayscale_cam = eigen_cam(input_tensor=tensor)[0]  # [640, 640] 0-1

    # Overlay on the 640×640 crop
    overlay_640 = show_cam_on_image(crop_float, grayscale_cam, use_rgb=True)

    # Resize back to original crop size
    overlay = cv2.resize(overlay_640, (w, h))
    cam_resized = cv2.resize(grayscale_cam, (w, h))

    return overlay, cam_resized

# ── Process frames ────────────────────────────────────────────────────────────
frames = sorted([f for f in os.listdir(FRAMES_DIR)
                 if f.lower().endswith(('.jpg', '.png'))])[:8]
print(f"\nProcessing {len(frames)} frames...\n")

saved = 0
for idx, fname in enumerate(frames):
    fpath   = os.path.join(FRAMES_DIR, fname)
    img     = cv2.imread(fpath)
    if img is None:
        continue
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W    = img.shape[:2]

    # ── YOLO detection ────────────────────────────────────────────────────────
    with torch.no_grad():
        results = yolo(fpath, imgsz=640, conf=0.20, verbose=False)[0]
    boxes = results.boxes

    if boxes is None or len(boxes) == 0:
        print(f"  ✗ {fname} — no detection")
        continue

    # Highest-confidence box
    confs   = boxes.conf.cpu().numpy()
    best_i  = int(np.argmax(confs))
    x1, y1, x2, y2 = map(int, boxes.xyxy[best_i].tolist())
    det_cls  = int(boxes.cls[best_i])
    det_conf = float(confs[best_i])

    x1c = max(0, x1); y1c = max(0, y1)
    x2c = min(W, x2); y2c = min(H, y2)
    crop = img_rgb[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        continue

    # ── EigenCAM on crop ──────────────────────────────────────────────────────
    cam_overlay, cam_gray = get_eigencam(crop)

    # ── Paste cam overlay back into full frame ────────────────────────────────
    full_overlay = img_rgb.copy()
    full_overlay[y1c:y2c, x1c:x2c] = cv2.resize(
        cam_overlay, (x2c - x1c, y2c - y1c))

    col = COLORS[det_cls]
    cv2.rectangle(full_overlay, (x1, y1), (x2, y2), col, 2)
    label = f"{CLASSES[det_cls]} {det_conf:.2f}"
    cv2.putText(full_overlay, label, (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor('#0a1628')

    fig.suptitle(
        f"{fname}\nDetected: {CLASSES[det_cls]} ({det_conf:.2f})",
        fontsize=11, fontweight='bold', color='white')

    panels = [
        (img_rgb,      "Original frame",         None),
        (crop,         "Detected coral crop",     None),
        (cam_gray,     "EigenCAM activation",     'jet'),
        (full_overlay, "Overlay on full frame",   None),
    ]
    for ax, (img_p, title, cmap) in zip(axes, panels):
        ax.imshow(img_p, cmap=cmap)
        ax.set_title(title, color='#94a3b8', fontsize=9)
        ax.axis('off')
        ax.set_facecolor('#112240')

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"gradcam_{saved:03d}_{CLASSES[det_cls]}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0a1628')
    plt.close()
    print(f"  ✓ {os.path.basename(out)}  |  {CLASSES[det_cls]} ({det_conf:.2f})")
    saved += 1

print(f"\n✓ Done — {saved} outputs saved to {OUTPUT_DIR}")
