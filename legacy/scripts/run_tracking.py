"""
Step 3: ByteTrack Tracking on CoralVOS frames
- Uses YOLO bounding boxes for detection/tracking
- Uses GT label files for class assignment (fixes YOLO misclassification)
- Sliding window augmentation
- Saves [class_id_onehot, confidence] per timestep
Run: python run_tracking.py
"""

import os, cv2, json, numpy as np
from collections import defaultdict
from ultralytics import YOLO

# ── PATHS ─────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.expanduser("~/coral_project/model/best.pt")
CORALVOS_DIR = os.path.expanduser("~/coral_project/VIDEO/frames/coralvos")
OUT_DIR      = os.path.expanduser("~/coral_project/tracking")
SEQ_DIR      = os.path.join(OUT_DIR, "sequences")
os.makedirs(SEQ_DIR, exist_ok=True)

CLASSES     = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
MIN_FRAMES  = 5
SEQ_LEN     = 50
STRIDE      = 10
IOU_THRESH  = 0.4   # IoU threshold to match YOLO box to GT box

# ── GET VIDEO DIRS ────────────────────────────────────────────────────────────
def get_video_dirs(base_dir):
    """Get image dirs only (skip _labels dirs)."""
    dirs = []
    for entry in sorted(os.listdir(base_dir)):
        if entry.endswith("_labels"):
            continue
        full = os.path.join(base_dir, entry)
        if not os.path.isdir(full):
            continue
        imgs = sorted([f for f in os.listdir(full)
                       if f.lower().endswith(('.jpg', '.png'))])
        if imgs:
            dirs.append((entry, full, imgs))
    return dirs

# ── LOAD GT LABELS FOR A FRAME ────────────────────────────────────────────────
def load_gt_boxes(video_name, frame_name, base_dir, img_w, img_h):
    """
    Load GT boxes from the _labels folder for this video.
    Returns list of {class_id, x1, y1, x2, y2}
    """
    labels_dir = os.path.join(base_dir, f"{video_name}_labels")
    lbl_file   = os.path.join(labels_dir, frame_name.rsplit('.', 1)[0] + '.txt')
    boxes = []
    if not os.path.exists(lbl_file):
        return boxes
    with open(lbl_file) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5:
                continue
            cls_id = int(float(p[0]))
            cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            x1 = (cx - w/2) * img_w
            y1 = (cy - h/2) * img_h
            x2 = (cx + w/2) * img_w
            y2 = (cy + h/2) * img_h
            boxes.append({"class_id": cls_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes

# ── IoU ───────────────────────────────────────────────────────────────────────
def compute_iou(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

def match_gt_class(pred_box, gt_boxes):
    """
    Match a YOLO predicted box to the nearest GT box by IoU.
    Returns GT class_id if IoU >= threshold, else None.
    """
    best_iou, best_cls = 0, None
    pb = [pred_box[0], pred_box[1], pred_box[2], pred_box[3]]
    for gb in gt_boxes:
        iou = compute_iou(pb, [gb["x1"], gb["y1"], gb["x2"], gb["y2"]])
        if iou > best_iou:
            best_iou = iou
            best_cls = gb["class_id"]
    return best_cls if best_iou >= IOU_THRESH else None

# ── TRACK VIDEO ───────────────────────────────────────────────────────────────
def track_video(model, video_name, frame_dir, frame_files):
    print(f"\n  Tracking: {video_name} ({len(frame_files)} frames)")
    coral_sequences = {}

    for frame_idx, fname in enumerate(frame_files):
        img_path = os.path.join(frame_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue
        ih, iw = img.shape[:2]

        # Load GT boxes for this frame
        gt_boxes = load_gt_boxes(video_name, fname, CORALVOS_DIR, iw, ih)

        results = model.track(
            source=img_path, imgsz=640,
            conf=CONF_THRESH, iou=0.45,
            tracker="bytetrack.yaml",
            persist=True, verbose=False,
        )
        if not results or results[0].boxes is None:
            continue
        boxes = results[0].boxes
        if boxes.id is None:
            continue

        track_ids = boxes.id.cpu().numpy().astype(int)
        confs     = boxes.conf.cpu().numpy()
        pred_xyxy = boxes.xyxy.cpu().numpy()
        yolo_cls  = boxes.cls.cpu().numpy().astype(int)

        for tid, conf, p_box, y_cls in zip(track_ids, confs, pred_xyxy, yolo_cls):
            # Use GT class if available, else fall back to YOLO prediction
            gt_cls = match_gt_class(p_box, gt_boxes)
            cls_id = gt_cls if gt_cls is not None else int(y_cls)

            coral_id = f"coral_{tid}"
            if coral_id not in coral_sequences:
                coral_sequences[coral_id] = []
            coral_sequences[coral_id].append({
                "frame":    frame_idx,
                "filename": fname,
                "class_id": cls_id,
                "conf":     round(float(conf), 4),
                "gt_used":  gt_cls is not None,
            })

    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}
    print(f"    Corals tracked: {len(coral_sequences)} total, {len(valid)} valid (≥{MIN_FRAMES} frames)")

    # Show class distribution for this video
    from collections import Counter
    all_cls = [fr["class_id"] for seq in valid.values() for fr in seq]
    dist = Counter(all_cls)
    for cls_id, name in CLASSES.items():
        print(f"      {name}: {dist.get(cls_id, 0)} frames")

    return valid

# ── SLIDING WINDOW ────────────────────────────────────────────────────────────
def sliding_window_sequences(frames, seq_len, stride):
    windows = []
    if len(frames) <= seq_len:
        windows.append(frames)
    else:
        for start in range(0, len(frames) - seq_len + 1, stride):
            windows.append(frames[start:start + seq_len])
        if frames[-seq_len:] not in windows:
            windows.append(frames[-seq_len:])
    return windows

# ── BUILD LSTM DATASET ────────────────────────────────────────────────────────
def build_lstm_dataset(seq_dir, out_path):
    X, y, meta = [], [], []

    for video_name in sorted(os.listdir(seq_dir)):
        vid_dir = os.path.join(seq_dir, video_name)
        if not os.path.isdir(vid_dir):
            continue
        for seq_file in sorted(os.listdir(vid_dir)):
            if not seq_file.endswith(".json"):
                continue
            with open(os.path.join(vid_dir, seq_file)) as f:
                seq = json.load(f)
            frames = seq["frames"]
            if len(frames) < MIN_FRAMES:
                continue

            windows = sliding_window_sequences(frames, SEQ_LEN, STRIDE)
            actual_classes = [fr["class_id"] for fr in frames]
            label = max(set(actual_classes), key=actual_classes.count)

            for win in windows:
                features = []
                for fr in win:
                    onehot = [0.0, 0.0, 0.0]
                    onehot[fr["class_id"]] = 1.0
                    features.append(onehot + [fr["conf"]])
                while len(features) < SEQ_LEN:
                    features.append([0.0, 0.0, 0.0, 0.0])
                X.append(features)
                y.append(label)
                meta.append({"video": video_name, "coral": seq_file.replace(".json", ""),
                             "n_frames": len(frames)})

    dataset = {
        "X": X, "y": y, "meta": meta,
        "seq_len": SEQ_LEN, "n_features": 4,
        "n_samples": len(X), "classes": CLASSES,
        "feature_desc": "[Healthy_oh, Bleached_oh, Dead_oh, confidence]"
    }
    with open(out_path, "w") as f:
        json.dump(dataset, f, indent=2)

    from collections import Counter
    dist = Counter(y)
    print(f"\n✓ LSTM dataset: {len(X)} sequences → {out_path}")
    print("  Class distribution:")
    for cls_id, name in CLASSES.items():
        print(f"    {name}: {dist.get(cls_id, 0)}")

# ── SAVE SEQUENCES ────────────────────────────────────────────────────────────
def save_sequences(video_name, sequences):
    vid_dir = os.path.join(SEQ_DIR, video_name)
    os.makedirs(vid_dir, exist_ok=True)
    # Clear old sequences first
    for f in os.listdir(vid_dir):
        os.remove(os.path.join(vid_dir, f))
    for coral_id, frames in sequences.items():
        with open(os.path.join(vid_dir, f"{coral_id}.json"), "w") as f:
            json.dump({"video": video_name, "coral_id": coral_id,
                       "n_frames": len(frames), "frames": frames}, f, indent=2)
    print(f"    Saved {len(sequences)} sequences → {vid_dir}")

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print("\n=== ByteTrack Tracking (CoralVOS) — GT labels for class ===\n")

    model = YOLO(MODEL_PATH)
    video_dirs = get_video_dirs(CORALVOS_DIR)
    print(f"Found {len(video_dirs)} video(s).")

    counts = {}
    for video_name, frame_dir, frame_files in video_dirs:
        sequences = track_video(model, video_name, frame_dir, frame_files)
        save_sequences(video_name, sequences)
        counts[video_name] = len(sequences)

    lstm_out = os.path.join(OUT_DIR, "lstm_dataset.json")
    build_lstm_dataset(SEQ_DIR, lstm_out)

    print("\n=== Tracking Summary ===")
    for vid, cnt in counts.items():
        print(f"  {vid}: {cnt} raw sequences")
    print(f"  TOTAL: {sum(counts.values())} raw sequences")

if __name__ == "__main__":
    main()
