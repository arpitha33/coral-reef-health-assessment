"""
process_video35.py
- Tracks coralvos_video35 (owner-confirmed Healthy) with YOLOv8s + ByteTrack
- Removes the 27 flawed coralvos_video8 sequences (single mislabeled track,
  sliding-window duplicated 27x) from lstm_dataset_expanded.json
- Adds the new video35 sequences
- Saves to a NEW file (does not overwrite the original) so you can review first
"""

import os, json
from collections import Counter
from pathlib import Path
from ultralytics import YOLO

# ── PATHS ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "models" / "model" / "best.pt"
FRAME_DIR = REPO_ROOT / "VIDEO" / "frames" / "coralvos" / "video35"
# ^ if you haven't copied video35 into the project structure yet, run:
#   cp -r "/mnt/c/Users/Arpitha/Downloads/coralvos_imgs/dataset/video35" \
#         <repo>/VIDEO/frames/coralvos/video35
DATASET_PATH = REPO_ROOT / "data" / "sequences" / "lstm_dataset_expanded.json"
OUT_PATH = REPO_ROOT / "legacy" / "datasets" / "lstm_dataset_corrected.json"

CLASSES     = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
MIN_FRAMES  = 5
SEQ_LEN     = 50
STRIDE      = 10
VIDEO_NAME  = "coralvos_video35"
VIDEO_TO_REMOVE = "coralvos_video8"
LABEL_OVERRIDE  = 0  # Healthy — owner-confirmed via direct visual inspection, not circular

# ── SLIDING WINDOW (same as run_tracking_new.py) ───────────────────────────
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

# ── TRACK A FOLDER OF FRAMES (same as run_tracking_new.py) ─────────────────
def track_frames(model, video_name, frame_dir, label_override=None):
    frame_files = sorted([f for f in os.listdir(frame_dir)
                          if f.lower().endswith(('.jpg', '.png'))])
    if not frame_files:
        print(f"  ⚠ No frames found in {frame_dir}")
        return {}

    print(f"\n  Tracking: {video_name} ({len(frame_files)} frames)", end="")
    print(f" [label override → {CLASSES[label_override]}]" if label_override is not None else " [YOLOv8s weak supervision]")

    coral_sequences = {}
    for frame_idx, fname in enumerate(frame_files):
        img_path = os.path.join(frame_dir, fname)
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
            # X always reflects actual YOLO per-frame prediction — override
            # only ever touches the sequence-level label y below.
            cls_id = int(y_cls)
            coral_id = f"coral_{tid}"
            coral_sequences.setdefault(coral_id, []).append({
                "frame": frame_idx, "filename": fname,
                "class_id": cls_id, "conf": round(float(conf), 4),
            })

    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}
    print(f"    Corals tracked: {len(coral_sequences)} total, {len(valid)} valid")
    all_cls = [fr["class_id"] for seq in valid.values() for fr in seq]
    dist = Counter(all_cls)
    for cls_id, name in CLASSES.items():
        if dist.get(cls_id, 0) > 0:
            print(f"      {name}: {dist[cls_id]} frames")
    return valid

# ── CONVERT TO LSTM FORMAT (same as run_tracking_new.py) ───────────────────
def sequences_to_lstm(video_name, sequences, label_override=None):
    X, y, meta = [], [], []
    for coral_id, frames in sequences.items():
        windows = sliding_window_sequences(frames, SEQ_LEN, STRIDE)
        if label_override is not None:
            label = label_override
        else:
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
            meta.append({"video": video_name, "coral": coral_id,
                         "n_frames": len(frames), "source": "new"})
    return X, y, meta

# ── MAIN ────────────────────────────────────────────────────────────────────
def main():
    print(f"=== Tracking {VIDEO_NAME} ===")
    if not os.path.exists(FRAME_DIR):
        print(f"ERROR: {FRAME_DIR} not found. Update FRAME_DIR or copy the frames there first.")
        return
    model = YOLO(MODEL_PATH)
    sequences = track_frames(model, VIDEO_NAME, FRAME_DIR, label_override=LABEL_OVERRIDE)
    new_X, new_y, new_meta = sequences_to_lstm(VIDEO_NAME, sequences, label_override=LABEL_OVERRIDE)
    print(f"\n  → {len(new_X)} LSTM sequences generated for {VIDEO_NAME}")

    print(f"\n=== Loading existing dataset: {DATASET_PATH} ===")
    with open(DATASET_PATH) as f:
        data = json.load(f)

    X, y, meta = data["X"], data["y"], data["meta"]
    print(f"  Before: {len(X)} total sequences")

    # Remove all video8 entries (all 27 were duplicate windows of one flawed track)
    keep_idx = [i for i, m in enumerate(meta) if m["video"] != VIDEO_TO_REMOVE]
    removed = len(meta) - len(keep_idx)
    X = [X[i] for i in keep_idx]
    y = [y[i] for i in keep_idx]
    meta = [meta[i] for i in keep_idx]
    print(f"  Removed {removed} sequences from {VIDEO_TO_REMOVE}")

    # Add video35
    X.extend(new_X)
    y.extend(new_y)
    meta.extend(new_meta)
    print(f"  Added {len(new_X)} sequences from {VIDEO_NAME}")
    print(f"  After: {len(X)} total sequences")

    corrected = {
        "X": X, "y": y, "meta": meta,
        "seq_len": SEQ_LEN, "n_features": 4, "n_samples": len(X),
        "classes": CLASSES,
        "feature_desc": "[Healthy_oh, Bleached_oh, Dead_oh, confidence]"
    }
    with open(OUT_PATH, "w") as f:
        json.dump(corrected, f, indent=2)

    dist = Counter(y)
    print(f"\n=== Final class distribution ===")
    for cls_id, name in CLASSES.items():
        print(f"  {name}: {dist.get(cls_id, 0)}")
    print(f"\n✓ Saved → {OUT_PATH}")
    print(f"  (original {DATASET_PATH} untouched — review this file, then rename it in if it looks right)")

if __name__ == "__main__":
    main()

