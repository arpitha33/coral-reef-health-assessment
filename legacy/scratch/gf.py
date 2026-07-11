import os
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")
FRAMES_DIR = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")
OUTPUT_DIR = os.path.expanduser("~/coral_project/gradcam_output")

model = YOLO(MODEL_PATH)
CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}

frames = sorted([f for f in os.listdir(FRAMES_DIR)
                 if f.lower().endswith(('.jpg','.png'))])

found = {0: False, 1: False, 2: False}
idx = 6

for fname in frames:
    if all(found.values()): break
    fpath = os.path.join(FRAMES_DIR, fname)
    results = model(fpath, imgsz=640, conf=0.25, verbose=False)[0]
    if results.boxes is None or len(results.boxes) == 0: continue
    cls = int(results.boxes.cls[0])
    if found[cls]: continue

    import cv2, numpy as np, matplotlib.pyplot as plt, matplotlib.patches as mp
    img = cv2.imread(fpath)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    heatmap = np.zeros((H, W), dtype=np.float32)
    COLORS = {0:(0,200,80), 1:(255,180,0), 2:(220,50,50)}
    det_info = []
    for box in results.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        c = int(box.cls[0])
        heatmap[max(0,y1):min(H,y2), max(0,x1):min(W,x2)] = np.maximum(
            heatmap[max(0,y1):min(H,y2), max(0,x1):min(W,x2)], conf)
        det_info.append((x1,y1,x2,y2,c,conf))

    heatmap = cv2.GaussianBlur(heatmap,(51,51),0)
    if heatmap.max() > 0: heatmap /= heatmap.max()
    heatmap_color = cv2.applyColorMap((heatmap*255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.5, heatmap_rgb, 0.5, 0)

    for (x1,y1,x2,y2,c,conf) in det_info:
        col = COLORS[c]
        cv2.rectangle(overlay,(x1,y1),(x2,y2),col,2)
        cv2.putText(overlay,f"{CLASSES[c]} {conf:.2f}",(x1,max(y1-6,0)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,col,1)

    fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=(15,5))
    fig.suptitle(f"Sample — {CLASSES[cls]} detection", fontsize=13)
    ax1.imshow(img_rgb); ax1.set_title("Original frame"); ax1.axis('off')
    ax2.imshow(heatmap,cmap='jet'); ax2.set_title("Activation heatmap"); ax2.axis('off')
    ax3.imshow(overlay); ax3.set_title("Overlay + detections"); ax3.axis('off')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"gradcam_{idx:03d}_{CLASSES[cls]}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight'); plt.close()
    print(f"✓ {os.path.basename(out)}")
    found[cls] = True
    idx += 1

print("\nDone")

