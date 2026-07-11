"""
finalize_video35.py
Re-tracks video35, applies manual keep/trim/drop rules per coral track
(based on visual review of H/D transition patterns), then removes video8
and adds the cleaned video35 sequences to a corrected dataset.
"""

import os, json
from collections import Counter
from ultralytics import YOLO

MODEL_PATH   = os.path.expanduser("~/coral_project/model/best.pt")
FRAME_DIR    = os.path.expanduser("~/coral_project/VIDEO/frames/coralvos/video35")
DATASET_PATH = os.path.expanduser("~/coral_project/tracking/lstm_dataset_expanded.json")
OUT_PATH     = os.path.expanduser("~/coral_project/tracking/lstm_dataset_corrected_v2.json")

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
MIN_FRAMES  = 5
SEQ_LEN     = 50
STRIDE      = 10
VIDEO_NAME       = "coralvos_video35"
VIDEO_TO_REMOVE  = "coralvos_video8"
LABEL_OVERRIDE   = 0  # Healthy

# Manual rules from visual/pattern review of the diagnostic output:
TRACK_RULES = {
    "coral_1":  {"start": 59, "end": None},   # keep clean tail only (drop noisy 15-59 block)
    "coral_9":  "drop",                       # majority Dead-detected, too contaminated
    "coral_6":  "drop",                       # 5 frames, mixed, too short/ambiguous
    "coral_12": {"start": 0, "end": None},    # clean, keep all
    "coral_16": {"start": 0, "end": None},    # clean, keep all
    "coral_24": {"start": 12, "end": None},   # drop noisy track-init start, keep clean tail
}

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
    frame_files = sorted([f for f in os.listdir(frame_dir)
                          if f.lower().endswith(('.jpg', '.png'))])
    coral_sequences = {}
    print(f"Tracking {video_name} ({len(frame_files)} frames)...")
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
    return coral_sequences

def apply_track_rules(coral_sequences):
    filtered = {}
    for coral_id, frames in coral_sequences.items():
        if len(frames) < MIN_FRAMES:
            continue
        rule = TRACK_RULES.get(coral_id)
        if rule == "drop":
            print(f"  Dropping {coral_id} ({len(frames)} frames) — flagged as contaminated on review")
            continue
        if rule is None:
            print(f"  WARNING: {coral_id} has no manual rule — keeping as-is, review this track too")
            filtered[coral_id] = frames
            continue
        start, end = rule["start"], (rule["end"] if rule["end"] is not None else len(frames))
        trimmed = frames[start:end]
        if len(trimmed) < MIN_FRAMES:
            print(f"  Skipping {coral_id} — trimmed below MIN_FRAMES")
            continue
        if len(trimmed) != len(frames):
            print(f"  Trimming {coral_id}: {len(frames)} -> {len(trimmed)} frames (kept [{start}:{end}])")
        else:
            print(f"  Keeping {coral_id}: {len(frames)} frames (clean, no trim needed)")
        filtered[coral_id] = trimmed
    return filtered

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
    raw = track_frames(model, VIDEO_NAME, FRAME_DIR)
    print(f"\nRaw tracks found: {len(raw)}")
    filtered = apply_track_rules(raw)
    print(f"Tracks kept after manual review: {len(filtered)}")

    new_X, new_y, new_meta = sequences_to_lstm(VIDEO_NAME, filtered, LABEL_OVERRIDE)
    print(f"\n-> {len(new_X)} LSTM sequences generated for {VIDEO_NAME}")

    print(f"\nLoading existing dataset: {DATASET_PATH}")
    with open(DATASET_PATH) as f:
        data = json.load(f)
    X, y, meta = data["X"], data["y"], data["meta"]
    print(f"Before: {len(X)} total sequences")

    keep_idx = [i for i, m in enumerate(meta) if m["video"] != VIDEO_TO_REMOVE]
    removed = len(meta) - len(keep_idx)
    X = [X[i] for i in keep_idx]; y = [y[i] for i in keep_idx]; meta = [meta[i] for i in keep_idx]
    print(f"Removed {removed} sequences from {VIDEO_TO_REMOVE}")

    X.extend(new_X); y.extend(new_y); meta.extend(new_meta)
    print(f"Added {len(new_X)} sequences from {VIDEO_NAME}")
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
