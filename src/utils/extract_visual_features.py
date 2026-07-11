"""
extract_visual_features.py

Extracts 512-dim visual features from YOLOv8s backbone (layer 8, C2f block)
for each detected coral crop per frame.

Video-level split (NO leakage):
  video8  → train
  video75 → val
  video79 → test

Generates: lstm_dataset_visual.json
  X: sequences of 512-dim feature vectors
  y: health class labels
  split: train/val/test tag per sequence

Run: python3 extract_visual_features.py
"""

import os, cv2, json, torch
import numpy as np
import torch.nn as nn
from ultralytics import YOLO
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.expanduser("~/coral_project/model/best.pt")
CORALVOS_DIR = os.path.expanduser("~/coral_project/VIDEO/frames/coralvos")
OUTPUT_PATH  = os.path.expanduser("~/coral_project/tracking/lstm_dataset_visual.json")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

CLASSES   = {0: "Healthy", 1: "Bleached", 2: "Dead"}
SEQ_LEN   = 50
STRIDE    = 10
FEAT_DIM  = 512

# Video-level split — clean, no leakage
VIDEO_SPLITS = {
    "coralvos_video8":  "train",
    "coralvos_video75": "val",
    "coralvos_video79": "test",
}

# ── Load YOLOv8s ──────────────────────────────────────────────────────────────
yolo    = YOLO(MODEL_PATH)
yolo_nn = yolo.model
yolo_nn.eval()
print("✓ YOLOv8s loaded")

# ── Feature extractor — hooks into backbone layer 8 (C2f, 512ch) ─────────────
class BackboneFeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model    = model
        self.features = None
        # Hook into layer 8 — deepest C2f block
        model.model[8].register_forward_hook(self._hook)

    def _hook(self, module, input, output):
        # output: [B, 512, H, W] — global average pool to [B, 512]
        self.features = output.detach().mean(dim=[2, 3])  # [B, 512]

    def forward(self, x):
        with torch.no_grad():
            _ = self.model(x)
        return self.features  # [B, 512]

extractor = BackboneFeatureExtractor(yolo_nn)
print("✓ Feature extractor hooked into backbone layer 8 (512-dim)")

# ── Helper: extract feature vector from crop ──────────────────────────────────
def extract_feature(crop_rgb):
    """crop_rgb: H×W×3 uint8 numpy → 512-dim float32 numpy vector"""
    resized = cv2.resize(crop_rgb, (640, 640))
    tensor  = torch.from_numpy(
                resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    feat    = extractor(tensor)  # [1, 512]
    return feat.squeeze(0).cpu().numpy()  # [512]

# ── Helper: read label file ───────────────────────────────────────────────────
def read_labels(label_path):
    """Returns list of (cls_id, xc, yc, w, h) normalized"""
    annotations = []
    if not os.path.exists(label_path):
        return annotations
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                annotations.append((cls_id, xc, yc, w, h))
    return annotations

# ── Process each video ────────────────────────────────────────────────────────
all_sequences = []
all_labels    = []
all_splits    = []

for video_name, split in VIDEO_SPLITS.items():
    frames_dir = os.path.join(CORALVOS_DIR, video_name)
    labels_dir = os.path.join(CORALVOS_DIR, f"{video_name}_labels")

    if not os.path.exists(frames_dir):
        print(f"  ✗ {video_name} not found, skipping")
        continue

    print(f"\nProcessing {video_name} ({split})...")

    # Get sorted frame list
    frame_files = sorted([f for f in os.listdir(frames_dir)
                          if f.lower().endswith(('.jpg', '.png'))])
    print(f"  Frames: {len(frame_files)}")

    # ── Per-frame feature extraction ──────────────────────────────────────────
    # Group detections by class — build per-class tracklets
    class_tracks = defaultdict(list)  # cls_id → list of (frame_idx, feat_vector)

    for frame_idx, fname in enumerate(frame_files):
        fpath      = os.path.join(frames_dir, fname)
        stem       = os.path.splitext(fname)[0]
        label_path = os.path.join(labels_dir, stem + ".txt")

        img = cv2.imread(fpath)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W    = img.shape[:2]

        annotations = read_labels(label_path)
        if not annotations:
            # No annotation — append zero vector to all active tracks
            for cls_id in class_tracks:
                class_tracks[cls_id].append((frame_idx, np.zeros(FEAT_DIM, dtype=np.float32)))
            continue

        # For each annotation, extract crop feature
        seen_classes = set()
        for (cls_id, xc, yc, w, h) in annotations:
            # Convert normalized coords to pixel coords
            x1 = max(0, int((xc - w/2) * W))
            y1 = max(0, int((yc - h/2) * H))
            x2 = min(W, int((xc + w/2) * W))
            y2 = min(H, int((yc + h/2) * H))

            crop = img_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            feat = extract_feature(crop)
            class_tracks[cls_id].append((frame_idx, feat))
            seen_classes.add(cls_id)

        # Classes not seen this frame → zero vector
        for cls_id in class_tracks:
            if cls_id not in seen_classes:
                class_tracks[cls_id].append((frame_idx, np.zeros(FEAT_DIM, dtype=np.float32)))

    # ── Sliding window sequence generation ───────────────────────────────────
    video_seqs = 0
    for cls_id, track in class_tracks.items():
        feats = [f for (_, f) in track]
        n     = len(feats)

        # Generate sequences with sliding window
        for start in range(0, n - SEQ_LEN + 1, STRIDE):
            seq = feats[start:start + SEQ_LEN]
            if len(seq) == SEQ_LEN:
                all_sequences.append([f.tolist() for f in seq])
                all_labels.append(cls_id)
                all_splits.append(split)
                video_seqs += 1

    print(f"  Classes found: {list(class_tracks.keys())}")
    print(f"  Sequences generated: {video_seqs}")
    for cls_id in class_tracks:
        print(f"    {CLASSES[cls_id]}: {len(class_tracks[cls_id])} frames")

# ── Summary ───────────────────────────────────────────────────────────────────
from collections import Counter
print(f"\n{'='*50}")
print(f"FEATURE EXTRACTION COMPLETE")
print(f"{'='*50}")
print(f"Total sequences : {len(all_sequences)}")
print(f"Feature dim     : {FEAT_DIM}")
print(f"Class dist      : {dict(Counter(all_labels))}")
print(f"Split dist      : {dict(Counter(all_splits))}")

split_class = defaultdict(Counter)
for label, split in zip(all_labels, all_splits):
    split_class[split][label] += 1
for split in ['train', 'val', 'test']:
    print(f"  {split:5s}: {dict(split_class[split])}")

# ── Save ──────────────────────────────────────────────────────────────────────
dataset = {
    "X"           : all_sequences,
    "y"           : all_labels,
    "splits"      : all_splits,
    "feat_dim"    : FEAT_DIM,
    "seq_len"     : SEQ_LEN,
    "stride"      : STRIDE,
    "n_samples"   : len(all_sequences),
    "classes"     : CLASSES,
    "feature_desc": "512-dim YOLOv8s backbone layer8 C2f global avg pool",
    "video_splits": VIDEO_SPLITS,
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(dataset, f)

print(f"\n✓ Saved → {OUTPUT_PATH}")
print(f"  File size: {os.path.getsize(OUTPUT_PATH) / 1024 / 1024:.1f} MB")
