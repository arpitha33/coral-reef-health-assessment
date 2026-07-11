"""
finalize_healthy_all.py
Rebuilds the corrected dataset from the ORIGINAL base (lstm_dataset_expanded.json).

TEST side: removes coralvos_video8, adds coralvos_video35/120/27 as Healthy TEST.
TRAIN side: adds coralvos_video21/24 + yt_healthy1 + stock_healthy1 as Healthy TRAIN.

All additions: same whole-track sliding-window method, no purity filtering.

FIX vs finalize_healthy_test_consistent.py: that version stripped the "coralvos_"
prefix before building frame_dir, but actual folders on disk keep the prefix
(coralvos_video35, not video35). This version uses the real paths directly.
"""

import os, json
from collections import Counter
from ultralytics import YOLO

MODEL_PATH   = os.path.expanduser("~/coral_project/model/best.pt")
VIDEO_DIR    = os.path.expanduser("~/coral_project/VIDEO")
CORALVOS_DIR = os.path.join(VIDEO_DIR, "frames", "coralvos")
DATASET_PATH = os.path.expanduser("~/coral_project/tracking/lstm_dataset_expanded.json")
OUT_PATH     = os.path.expanduser("~/coral_project/tracking/lstm_dataset_corrected_final.json")

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
MIN_FRAMES  = 5
SEQ_LEN     = 50
STRIDE      = 10

VIDEO_TO_REMOVE = "coralvos_video8"

# (video_name, frame_dir, label_override, split)
# split is informational only -- actual routing happens in VIDEO_SPLIT
# inside lstm_attention_final.py, which needs updating separately after this runs.
ADDITIONS = [
    # TEST -- Healthy replacements for video8, visually confirmed
    ("coralvos_video35",  os.path.join(CORALVOS_DIR, "coralvos_video35"),  0, "test"),
    ("coralvos_video120", os.path.join(CORALVOS_DIR, "coralvos_video120"), 0, "test"),
    ("coralvos_video27",  os.path.join(CORALVOS_DIR, "coralvos_video27"),  0, "test"),
    # TRAIN -- additional Healthy sources, visually confirmed
    ("coralvos_video21",  os.path.join(CORALVOS_DIR, "coralvos_video21"),  0, "train"),
    ("coralvos_video24",  os.path.join(CORALVOS_DIR, "coralvos_video24"),  0, "train"),
    ("yt_healthy1",       os.path.join(VIDEO_DIR, "frames", "yt_healthy1"),     0, "train"),
    ("stock_healthy1",    os.path.join(VIDEO_DIR, "frames", "stock_healthy1"), 0, "train"),
]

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

def track_frames(model, video_name, frame_dir):
    if not os.path.exists(frame_dir):
        print(f"  WARNING: {frame_dir} not found — skipping {video_name}")
        return {}
    frame_files = sorted([f for f in os.listdir(frame_dir)
                          if f.lower().endswith(('.jpg', '.png'))])
    if not frame_files:
        print(f"  WARNING: no frames found in {frame_dir}")
        return {}
    print(f"\nTracking {video_name} ({len(frame_files)} frames)...")
    coral_sequences = {}
    for frame_idx, fname in enumerate(frame_files):
        img_path = os.path.join(frame_dir, fname)
        results = model.track(
            source=img_path, imgsz=640,
            conf=CONF_THRESH, iou=0.45,
            tracker="bytetrack.yaml",
            persist=True, verbose=False,
        )
        if not results or results[0].boxes is None or results[0].boxes.id is None:
            continue
        boxes = results[0].boxes
        track_ids = boxes.id.cpu().numpy().astype(int)
        confs     = boxes.conf.cpu().numpy()
        yolo_cls  = boxes.cls.cpu().numpy().astype(int)
        for tid, conf, y_cls in zip(track_ids, confs, yolo_cls):
            cls_id = int(y_cls)  # X always reflects real YOLO detection, never overridden
            coral_id = f"coral_{tid}"
            coral_sequences.setdefault(coral_id, []).append({
                "frame": frame_idx, "filename": fname,
                "class_id": cls_id, "conf": round(float(conf), 4),
            })
    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}
    print(f"  Corals tracked: {len(coral_sequences)} total, {len(valid)} valid (>= {MIN_FRAMES} frames)")
    for coral_id, frames in valid.items():
        print(f"    {coral_id}: {len(frames)} frames")
    return valid

def sequences_to_lstm(video_name, sequences, label_override):
    X, y, meta = [], [], []
    for coral_id, frames in sequences.items():
        windows = sliding_window_sequences(frames, SEQ_LEN, STRIDE)
        for win in windows:
            features = []
            for fr in win:
                onehot = [0.0, 0.0, 0.0]
                onehot[fr["class_id"]] = 1.0
                features.append(onehot + [fr["conf"]])
            while len(features) < SEQ_LEN:
                features.append([0.0, 0.0, 0.0, 0.0])
            X.append(features)
            y.append(label_override)
            meta.append({"video": video_name, "coral": coral_id,
                         "n_frames": len(frames), "source": "new"})
    return X, y, meta

def main():
    model = YOLO(MODEL_PATH)

    all_new_X, all_new_y, all_new_meta = [], [], []
    per_video_counts = {}

    for video_name, frame_dir, label, split in ADDITIONS:
        sequences = track_frames(model, video_name, frame_dir)
        X, y, meta = sequences_to_lstm(video_name, sequences, label)
        print(f"  -> {len(X)} LSTM sequences generated for {video_name} ({split})")
        per_video_counts[video_name] = len(X)
        all_new_X.extend(X); all_new_y.extend(y); all_new_meta.extend(meta)

    print(f"\n=== Total new sequences across {len(ADDITIONS)} videos: {len(all_new_X)} ===")
    for v, c in per_video_counts.items():
        print(f"    {v}: {c}")

    print(f"\nLoading ORIGINAL dataset: {DATASET_PATH}")
    with open(DATASET_PATH) as f:
        data = json.load(f)
    X, y, meta = data["X"], data["y"], data["meta"]
    print(f"Before: {len(X)} total sequences")

    keep_idx = [i for i, m in enumerate(meta) if m["video"] != VIDEO_TO_REMOVE]
    removed = len(meta) - len(keep_idx)
    X = [X[i] for i in keep_idx]; y = [y[i] for i in keep_idx]; meta = [meta[i] for i in keep_idx]
    print(f"Removed {removed} sequences from {VIDEO_TO_REMOVE}")

    X.extend(all_new_X); y.extend(all_new_y); meta.extend(all_new_meta)
    print(f"Added {len(all_new_X)} new sequences total")
    print(f"After: {len(X)} total sequences")

    corrected = {
        "X": X, "y": y, "meta": meta,
        "seq_len": SEQ_LEN, "n_features": 4, "n_samples": len(X),
        "classes": CLASSES,
        "feature_desc": "[Healthy_oh, Bleached_oh, Dead_oh, confidence]"
    }
    with open(OUT_PATH, "w") as f:
        json.dump(corrected, f, indent=2)

    dist = Counter(y)
    print("\n=== Final class distribution ===")
    for cls_id, name in CLASSES.items():
        print(f"  {name}: {dist.get(cls_id, 0)}")
    print(f"\n✓ Saved → {OUT_PATH}")

if __name__ == "__main__":
    main()
