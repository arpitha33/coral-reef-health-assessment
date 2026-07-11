"""
pipeline.py

Full coral-health inference pipeline: uploaded video -> class + confidence +
EigenCAM heatmap + attention weights.

Stages (per CLAUDE.md):
  CLAHE preprocessing -> YOLOv8s detection -> ByteTrack tracking ->
  Bi-LSTM + soft attention (classification) -> EigenCAM + attention (XAI)

Reuses logic from the existing tracking/ scripts rather than reimplementing it:
  - CLAHE params:        ~/coral_project/clahe_experiment.py (apply_clahe)
  - Tracking + features: ~/coral_project/run_tracking_new3.py
                          (latest, bug-fixed version -- new1/new2 predate a fix
                          for a label-leakage bug in per-frame feature extraction,
                          and new3 matches the feature format the shipped
                          lstm_attention_final.pt was actually trained on)
  - BiLSTM+Attention:     ~/coral_project/tracking/attention.viz.py
  - EigenCAM:             ~/coral_project/gradcam_fixed_dead.py

Note: CLAUDE.md documents run_tracking_new.py and gradcam_fixed_dead.py as living
under ~/coral_project/tracking/ -- on disk they're actually at ~/coral_project/
(one level up). Paths below point at the real locations.
"""

import base64
import io
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_WEIGHTS = REPO_ROOT / "models" / "model" / "best.pt"
LSTM_WEIGHTS = REPO_ROOT / "models" / "lstm_attention_final.pt"

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
CONF_THRESH = 0.25
# Per-class confidence floor applied after detection: Healthy gets a lower bar
# than Bleached/Dead so borderline-confidence Healthy boxes aren't discarded
# before they ever reach the tracker/LSTM.
CONF_THRESH_BY_CLASS = {0: 0.18, 1: CONF_THRESH, 2: CONF_THRESH}
# model.track()'s own conf= must be set to the lowest of the per-class floors,
# otherwise it discards low-confidence Healthy boxes before we ever see them.
YOLO_CALL_CONF = min(CONF_THRESH_BY_CLASS.values())
MIN_FRAMES = 5
SEQ_LEN = 50
DEVICE = torch.device("cpu")

# ── Debug logging (temporary -- tracking the Healthy/video8 -> Dead discrepancy) ──
# Toggle with CORAL_DEBUG=0 to silence. Prints go to stdout so they show up in
# the Flask dev server console alongside the request that triggered them.
DEBUG = os.environ.get("CORAL_DEBUG", "1") != "0"


def _dbg(msg):
    if DEBUG:
        print(f"[pipeline-debug] {msg}", flush=True)


# ── CLAHE preprocessing (clahe_experiment.py::apply_clahe) ──────────────────
def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ── Bi-LSTM + soft additive attention (tracking/attention.viz.py) ───────────
class BiLSTMAttention(nn.Module):
    def __init__(self, n_features=4, hidden_dim=64, attn_dim=32, n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_W = nn.Linear(hidden_dim * 2, attn_dim)
        self.attn_v = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x, lengths):
        B, T, _ = x.shape
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        mask = (torch.arange(T).unsqueeze(0).to(x.device) < lengths.unsqueeze(1))
        scores = self.attn_v(torch.tanh(self.attn_W(out))).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = self.dropout((out * weights).sum(dim=1))
        return self.fc(context), weights.squeeze(-1)


def _load_lstm():
    ckpt = torch.load(LSTM_WEIGHTS, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = BiLSTMAttention(
        n_features=cfg["n_features"], hidden_dim=cfg["hidden_dim"],
        attn_dim=cfg["attn_dim"], n_classes=cfg["n_classes"], dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ── EigenCAM wrapper (gradcam_fixed_dead.py) ─────────────────────────────────
class YOLOWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        out = preds[0] if isinstance(preds, (list, tuple)) else preds
        return out[:, 4:, :].sum(dim=-1)  # [B, nc]


def _get_eigencam(eigen_cam, crop_rgb):
    h, w = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb, (640, 640))
    crop_float = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    grayscale = eigen_cam(input_tensor=tensor)[0]  # [640,640] 0-1
    overlay_640 = show_cam_on_image(crop_float, grayscale, use_rgb=True)
    return cv2.resize(overlay_640, (w, h))


# ── Tracking + feature extraction (run_tracking_new3.py) ────────────────────
def _extract_frames(video_path, max_frames=300):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    reported_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    reported_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    reported_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    _dbg(f"_extract_frames: opening '{video_path}' "
         f"(container reports frame_count={reported_count}, fps={reported_fps}, "
         f"size={reported_w}x{reported_h}, max_frames cap={max_frames})")

    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(apply_clahe(frame))
    cap.release()
    if not frames:
        raise ValueError("No frames could be read from the uploaded video.")

    _dbg(f"_extract_frames: actually decoded {len(frames)} frames "
         f"(first frame shape={frames[0].shape})")
    if reported_count and len(frames) < reported_count:
        _dbg(f"_extract_frames: WARNING - decoded fewer frames ({len(frames)}) than "
             f"container-reported count ({int(reported_count)}); "
             f"{'hit max_frames cap' if len(frames) == max_frames else 'decode stopped early'}")
    return frames


def _track_frames(model, frames):
    """YOLOv8s + ByteTrack over an in-memory frame list. Mirrors
    run_tracking_new3.py::track_frames but takes decoded frames directly
    instead of reading a folder of image files."""
    coral_sequences = {}
    best_crop_by_track = {}  # track_id -> (conf, crop_rgb)

    frames_with_no_boxes = 0
    frames_with_no_track_id = 0
    filtered_by_class_thresh = 0

    for frame_idx, frame in enumerate(frames):
        results = model.track(
            source=frame, imgsz=640,
            conf=YOLO_CALL_CONF, iou=0.45,
            tracker="bytetrack.yaml",
            persist=True, verbose=False,
        )
        if not results or results[0].boxes is None:
            frames_with_no_boxes += 1
            _dbg(f"frame {frame_idx}: no detections")
            continue
        boxes = results[0].boxes
        if boxes.id is None:
            frames_with_no_track_id += 1
            _dbg(f"frame {frame_idx}: {len(boxes)} detection(s) but ByteTrack "
                 f"assigned no track id yet")
            continue

        track_ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        yolo_cls = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()

        det_strs = [
            f"track={tid} class={CLASSES.get(int(cid), cid)}({int(cid)}) conf={c:.3f}"
            for tid, c, cid in zip(track_ids, confs, yolo_cls)
        ]
        _dbg(f"frame {frame_idx}: {len(det_strs)} detection(s) at floor conf>={YOLO_CALL_CONF} "
             f"-> {', '.join(det_strs)}")

        h, w = frame.shape[:2]
        for tid, conf, cls_id, box in zip(track_ids, confs, yolo_cls, xyxy):
            cls_id = int(cls_id)
            if conf < CONF_THRESH_BY_CLASS.get(cls_id, CONF_THRESH):
                filtered_by_class_thresh += 1
                _dbg(f"frame {frame_idx}: dropping track={tid} class={CLASSES.get(cls_id, cls_id)} "
                     f"conf={conf:.3f} (below per-class threshold "
                     f"{CONF_THRESH_BY_CLASS.get(cls_id, CONF_THRESH)})")
                continue
            coral_id = f"coral_{tid}"
            coral_sequences.setdefault(coral_id, []).append({
                "frame": frame_idx,
                "class_id": cls_id,
                "conf": round(float(conf), 4),
            })

            prev = best_crop_by_track.get(coral_id)
            if prev is None or conf > prev[0]:
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    best_crop_by_track[coral_id] = (float(conf), crop_rgb)

    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}

    _dbg(f"_track_frames: {len(frames)} frames in -> "
         f"{frames_with_no_boxes} with no detections, "
         f"{frames_with_no_track_id} with detections but no track id yet, "
         f"{filtered_by_class_thresh} detection(s) dropped by per-class conf threshold")
    _dbg(f"_track_frames: {len(coral_sequences)} total track id(s) formed, "
         f"{len(valid)} valid (>= {MIN_FRAMES} frames)")
    for coral_id, seq in sorted(coral_sequences.items()):
        cls_dist = Counter(fr["class_id"] for fr in seq)
        dist_str = ", ".join(f"{CLASSES[c]}={n}" for c, n in sorted(cls_dist.items()))
        frame_range = f"[{seq[0]['frame']}-{seq[-1]['frame']}]"
        tag = "VALID" if len(seq) >= MIN_FRAMES else "dropped (too short)"
        _dbg(f"  {coral_id}: {len(seq)} frame(s) {frame_range}, class dist: {dist_str} "
             f"-- {tag}")

    return valid, best_crop_by_track


def _sequence_to_features(frames):
    """One window per track, matching run_tracking_new3.py's feature format:
    [Healthy_oh, Bleached_oh, Dead_oh, confidence], padded/truncated to SEQ_LEN."""
    window = frames[-SEQ_LEN:]
    features = []
    for fr in window:
        onehot = [0.0, 0.0, 0.0]
        onehot[fr["class_id"]] = 1.0
        features.append(onehot + [fr["conf"]])
    length = len(features)
    while len(features) < SEQ_LEN:
        features.append([0.0, 0.0, 0.0, 0.0])
    return features, length


_yolo_model = None
_lstm_model = None
_eigen_cam = None


def _get_models():
    global _yolo_model, _lstm_model, _eigen_cam
    if _yolo_model is None:
        _yolo_model = YOLO(YOLO_WEIGHTS)
        yolo_nn = _yolo_model.model
        yolo_nn.eval()
        wrapped = YOLOWrapper(yolo_nn)
        target_layers = [yolo_nn.model[8]]  # deepest backbone C2f, matches gradcam_fixed_dead.py
        _eigen_cam = EigenCAM(wrapped, target_layers)
    if _lstm_model is None:
        _lstm_model = _load_lstm()
    return _yolo_model, _lstm_model, _eigen_cam

def run_pipeline(video_path):
    """Runs the full pipeline on a video file and returns:
    {predicted_class, confidence, eigencam_heatmap_base64, attention_weights}
    """
    yolo_model, lstm_model, eigen_cam = _get_models()

    frames = _extract_frames(video_path)
    sequences, best_crops = _track_frames(yolo_model, frames)

    if not sequences:
        raise ValueError("No coral detections with a stable track were found in this video.")

    _dbg(f"run_pipeline: {len(sequences)} valid track(s) to choose from: "
         + ", ".join(f"{cid}(len={len(seq)})" for cid, seq in sequences.items()))

    # Pick the longest track as the representative sequence for classification + XAI.
    coral_id, track_frames_ = max(sequences.items(), key=lambda kv: len(kv[1]))
    features, length = _sequence_to_features(track_frames_)

    window = track_frames_[-SEQ_LEN:]
    cls_dist = Counter(fr["class_id"] for fr in window)
    dist_str = ", ".join(f"{CLASSES[c]}={n}" for c, n in sorted(cls_dist.items()))
    _dbg(f"run_pipeline: representative track = '{coral_id}' "
         f"(full length={len(track_frames_)}, fed to LSTM: {length} of {SEQ_LEN} timesteps, "
         f"frames [{window[0]['frame']}-{window[-1]['frame']}], class dist in window: {dist_str})")

    x = torch.tensor([features], dtype=torch.float32)
    lengths = torch.tensor([length], dtype=torch.long)

    with torch.no_grad():
        logits, attn_weights = lstm_model(x, lengths)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])

    predicted_class = CLASSES[pred_idx]
    attention_weights = attn_weights[0, :length].tolist()

    probs_str = ", ".join(f"{CLASSES[i]}={p:.4f}" for i, p in enumerate(probs.tolist()))
    _dbg(f"run_pipeline: LSTM output probs: {probs_str} -> "
         f"predicted={predicted_class} (confidence={confidence:.4f})")

    # EigenCAM on the highest-confidence crop from the representative track.
    crop_rgb = None
    if coral_id in best_crops:
        crop_rgb = best_crops[coral_id][1]
    elif best_crops:
        crop_rgb = max(best_crops.values(), key=lambda t: t[0])[1]

    if crop_rgb is not None:
        overlay = _get_eigencam(eigen_cam, crop_rgb)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        eigencam_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
    else:
        eigencam_b64 = None

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "eigencam_heatmap_base64": eigencam_b64,
        "attention_weights": attention_weights,
    }