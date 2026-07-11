"""
add_video27.py
Tracks coralvos_video27 (candidate Healthy), extracts every clean
contiguous Healthy run (>= MIN_FRAMES), and adds them on top of the
already-corrected v4 dataset (video8 removed, video35+video120 added) -> v5.
"""

import os, json
from collections import Counter
from pathlib import Path
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "models" / "model" / "best.pt"
FRAME_DIR = REPO_ROOT / "VIDEO" / "frames" / "coralvos" / "video27"
DATASET_PATH = REPO_ROOT / "legacy" / "datasets" / "lstm_dataset_corrected_v4.json"
OUT_PATH = REPO_ROOT / "legacy" / "datasets" / "lstm_dataset_corrected_v5.json"

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
MIN_FRAMES  = 5
SEQ_LEN     = 50
STRIDE      = 10
VIDEO_NAME      = "coralvos_video27"
LABEL_OVERRIDE  = 0  # Healthy -- make sure you've eyeballed the contact sheet first
TARGET_CLASS_ID = 0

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

def extract_clean_runs(frames, target_class_id, min_len):
    runs = []
    current = []
    for fr in frames:
        if fr["class_id"] == target_class_id:
            current.append(fr)
        else:
            if len(current) >= min_len:
                runs.append(current)
            current = []
    if len(current) >= min_len:
        runs.append(current)
    return runs

def sequences_to_lstm(video_name, sub_sequences, label_override):
    X, y, meta = [], [], []
    for coral_id, frames in sub_sequences:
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

    sub_sequences = []
    for coral_id, frames in raw.items():
        if len(frames) < MIN_FRAMES:
            continue
        clean_runs = extract_clean_runs(frames, TARGET_CLASS_ID, MIN_FRAMES)
        if not clean_runs:
            print(f"  {coral_id} ({len(frames)} frames): no clean Healthy run >= {MIN_FRAMES} — dropped")
            continue
        for i, run in enumerate(clean_runs):
            sub_id = f"{coral_id}" if len(clean_runs) == 1 else f"{coral_id}_{chr(97+i)}"
            print(f"  {coral_id} ({len(frames)} frames): clean run '{sub_id}' -> {len(run)} frames")
            sub_sequences.append((sub_id, run))

    new_X, new_y, new_meta = sequences_to_lstm(VIDEO_NAME, sub_sequences, LABEL_OVERRIDE)
    print(f"\n-> {len(new_X)} LSTM sequences generated for {VIDEO_NAME}")

    print(f"\nLoading existing dataset: {DATASET_PATH}")
    with open(DATASET_PATH) as f:
        data = json.load(f)
    X, y, meta = data["X"], data["y"], data["meta"]
    print(f"Before: {len(X)} total sequences")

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
