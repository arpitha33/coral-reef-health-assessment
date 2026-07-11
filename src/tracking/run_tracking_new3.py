"""
run_tracking_new.py
Processes ONLY new videos (6 CoralVOS + YouTube Bleached + YouTube Dead
+ video15 + video107 + video95_bleached + video95_dead)
and merges with existing lstm_dataset.json
"""

import os, cv2, json, numpy as np
from collections import defaultdict, Counter
from ultralytics import YOLO

# ── PATHS ─────────────────────────────────────────────────────────────────────
MODEL_PATH      = os.path.expanduser("~/coral_project/model/best.pt")
CORALVOS_DIR    = os.path.expanduser("~/coral_project/VIDEO/frames/coralvos")
BLEACHED_DIR    = os.path.expanduser("~/coral_project/VIDEO/bleached_yt/bleached_frames")
DEAD_DIR        = os.path.expanduser("~/coral_project/VIDEO/dead_yt/dead_frames")
OUT_DIR         = os.path.expanduser("~/coral_project/tracking")
SEQ_DIR         = os.path.join(OUT_DIR, "sequences")
EXISTING_DATASET = os.path.join(OUT_DIR, "lstm_dataset.json")
NEW_DATASET     = os.path.join(OUT_DIR, "lstm_dataset_expanded.json")
os.makedirs(SEQ_DIR, exist_ok=True)

CLASSES     = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
MIN_FRAMES  = 5
SEQ_LEN     = 50
STRIDE      = 10

# ── LABEL OVERRIDES FOR NEW CORALVOS VIDEOS ───────────────────────────────────
# You know these classes — override YOLOv8s weak supervision
# video26 = mixed → NOT in override map → YOLOv8s decides per sequence
VIDEO_LABEL_OVERRIDE = {
    "coralvos_video14": 2,   # Dead
    "coralvos_video22": 2,   # Dead
    "coralvos_video88": 2,   # Dead
    "coralvos_video25": 1,   # Bleached
    "coralvos_video29": 0,   # Healthy
    "coralvos_video15": 1,            # Bleached
    "coralvos_video107": 1,           # Bleached
    "coralvos_video95_bleached": 1,   # Bleached, frames 16-242
    "coralvos_video95_dead": 2,       # Dead, frames 243+
}

# ── NEW CORALVOS VIDEOS TO PROCESS ────────────────────────────────────────────
NEW_CORALVOS_VIDEOS = [
    "coralvos_video14",
    "coralvos_video22",
    "coralvos_video88",
    "coralvos_video25",
    "coralvos_video29",
    "coralvos_video26",
    "coralvos_video15",
    "coralvos_video107",
    "coralvos_video95_bleached",
    "coralvos_video95_dead",
]

# ── IoU ───────────────────────────────────────────────────────────────────────
def compute_iou(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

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

# ── TRACK A FOLDER OF FRAMES ──────────────────────────────────────────────────
def track_frames(model, video_name, frame_dir, label_override=None):
    """
    Run YOLOv8s + ByteTrack on a folder of frames.
    label_override: if set, force ALL sequences from this video to this class
    """
    frame_files = sorted([f for f in os.listdir(frame_dir)
                          if f.lower().endswith(('.jpg', '.png'))])
    if not frame_files:
        print(f"  ⚠ No frames found in {frame_dir}")
        return {}

    print(f"\n  Tracking: {video_name} ({len(frame_files)} frames)", end="")
    if label_override is not None:
        print(f" [label override → {CLASSES[label_override]}]")
    else:
        print(" [YOLOv8s weak supervision]")

    coral_sequences = {}

    for frame_idx, fname in enumerate(frame_files):
        img_path = os.path.join(frame_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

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
        yolo_cls  = boxes.cls.cpu().numpy().astype(int)

        for tid, conf, y_cls in zip(track_ids, confs, yolo_cls):
            # IMPORTANT: the per-frame feature (X) must ALWAYS be YOLOv8s's
            # actual detected class, never the label override. The override
            # only determines the sequence-level label y (handled in
            # sequences_to_lstm below). Feeding the override into X here
            # makes X literally encode the answer for every frame in an
            # overridden video -- trivially solvable by any model, which is
            # why accuracy/F1 were coming back at a suspicious 1.0000.
            cls_id = int(y_cls)

            coral_id = f"coral_{tid}"
            if coral_id not in coral_sequences:
                coral_sequences[coral_id] = []
            coral_sequences[coral_id].append({
                "frame":    frame_idx,
                "filename": fname,
                "class_id": cls_id,
                "conf":     round(float(conf), 4),
            })

    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}
    print(f"    Corals tracked: {len(coral_sequences)} total, {len(valid)} valid")

    # class distribution
    all_cls = [fr["class_id"] for seq in valid.values() for fr in seq]
    dist = Counter(all_cls)
    for cls_id, name in CLASSES.items():
        if dist.get(cls_id, 0) > 0:
            print(f"      {name}: {dist[cls_id]} frames")

    return valid

# ── CONVERT SEQUENCES TO LSTM FORMAT ─────────────────────────────────────────
def sequences_to_lstm(video_name, sequences, label_override=None):
    """Convert raw tracking sequences to LSTM X, y format."""
    X, y, meta = [], [], []

    for coral_id, frames in sequences.items():
        windows = sliding_window_sequences(frames, SEQ_LEN, STRIDE)

        # Determine label
        if label_override is not None:
            label = label_override
        else:
            # majority vote from YOLOv8s predictions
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
            meta.append({
                "video": video_name,
                "coral": coral_id,
                "n_frames": len(frames),
                "source": "new"
            })

    return X, y, meta

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print("\n=== Processing New Videos + Merging with Existing Dataset ===\n")

    model = YOLO(MODEL_PATH)

    all_new_X, all_new_y, all_new_meta = [], [], []

    # ── 1. New CoralVOS videos ─────────────────────────────────────────────
    print("── New CoralVOS Videos ──")
    for video_name in NEW_CORALVOS_VIDEOS:
        frame_dir = os.path.join(CORALVOS_DIR, video_name)
        if not os.path.exists(frame_dir):
            print(f"  ⚠ Skipping {video_name} — folder not found at {frame_dir}")
            continue
        label_override = VIDEO_LABEL_OVERRIDE.get(video_name, None)
        sequences = track_frames(model, video_name, frame_dir, label_override)
        X, y, meta = sequences_to_lstm(video_name, sequences, label_override)
        all_new_X.extend(X)
        all_new_y.extend(y)
        all_new_meta.extend(meta)
        print(f"    → {len(X)} LSTM sequences added")

    # ── 2. YouTube Bleached frames ─────────────────────────────────────────
    print("\n── YouTube Bleached Frames ──")
    for subdir in sorted(os.listdir(BLEACHED_DIR)):
        frame_dir = os.path.join(BLEACHED_DIR, subdir)
        if not os.path.isdir(frame_dir):
            continue
        sequences = track_frames(model, f"yt_bleached_{subdir}", frame_dir,
                                  label_override=1)  # Force Bleached
        X, y, meta = sequences_to_lstm(f"yt_bleached_{subdir}", sequences,
                                        label_override=1)
        all_new_X.extend(X)
        all_new_y.extend(y)
        all_new_meta.extend(meta)
        print(f"    → {len(X)} LSTM sequences added")

    # ── 3. YouTube Dead frames ─────────────────────────────────────────────
    print("\n── YouTube Dead Frames ──")
    for subdir in sorted(os.listdir(DEAD_DIR)):
        frame_dir = os.path.join(DEAD_DIR, subdir)
        if not os.path.isdir(frame_dir):
            continue
        sequences = track_frames(model, f"yt_dead_{subdir}", frame_dir,
                                  label_override=2)  # Force Dead
        X, y, meta = sequences_to_lstm(f"yt_dead_{subdir}", sequences,
                                        label_override=2)
        all_new_X.extend(X)
        all_new_y.extend(y)
        all_new_meta.extend(meta)
        print(f"    → {len(X)} LSTM sequences added")

    # ── 4. Load existing dataset and merge ────────────────────────────────
    print("\n── Merging with Existing Dataset ──")
    with open(EXISTING_DATASET) as f:
        existing = json.load(f)

    merged_X    = existing["X"] + all_new_X
    merged_y    = existing["y"] + all_new_y
    merged_meta = existing.get("meta", []) + all_new_meta

    # ── 5. Save expanded dataset ──────────────────────────────────────────
    dataset = {
        "X": merged_X,
        "y": merged_y,
        "meta": merged_meta,
        "seq_len": SEQ_LEN,
        "n_features": 4,
        "n_samples": len(merged_X),
        "classes": CLASSES,
        "feature_desc": "[Healthy_oh, Bleached_oh, Dead_oh, confidence]"
    }
    with open(NEW_DATASET, "w") as f:
        json.dump(dataset, f, indent=2)

    # ── 6. Summary ────────────────────────────────────────────────────────
    dist_new = Counter(all_new_y)
    dist_all = Counter(merged_y)

    print(f"\n=== Summary ===")
    print(f"Existing sequences : {existing['n_samples']}")
    print(f"New sequences added: {len(all_new_X)}")
    print(f"  Healthy  : {dist_new.get(0,0)}")
    print(f"  Bleached : {dist_new.get(1,0)}")
    print(f"  Dead     : {dist_new.get(2,0)}")
    print(f"\nFinal merged dataset: {len(merged_X)} sequences")
    print(f"  Healthy  : {dist_all.get(0,0)}")
    print(f"  Bleached : {dist_all.get(1,0)}")
    print(f"  Dead     : {dist_all.get(2,0)}")
    print(f"\n✓ Saved → {NEW_DATASET}")

if __name__ == "__main__":
    main()
